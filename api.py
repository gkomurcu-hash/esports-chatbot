"""OC Esports chatbot — FastAPI service.

Same logic as chat.py, only callable over the web:
- Same models (gemma3:4b + nomic-embed-text), same index (chroma_db / esports),
  same template (Griffin refusal + no guessing).
- For FIFA questions, a JP line is added to the top of the answer (same code
  check as in chat.py).
- ADD (v2): For admissions questions, the bot fetches the oc.edu/admissions
  page LIVE and bases its answer on that page. If the page cannot be fetched,
  it falls back to the normal RAG path.
- ADD (v3): For PCL questions, the bot fetches team + match data LIVE from
  the LeagueSpot API (roster and matches). If the API cannot be reached, it
  falls back to the normal RAG path.
- ADD (v4): Questions about joining esports (tryout / join / apply) do not go
  to the live sources, they go to RAG. Neither the admissions page nor the
  PCL data has joining information; the answer comes from the "How to join"
  section of the fact sheet.
- ADD (v5): PCL roster + match data is no longer raw JSON, it is parsed in
  Python into clean lines. For roster questions, ONLY the roster is sent.
  On Dec 1 the LLM mistook opponent names in the matches for the roster
  ("OC ESPORTS RANK and MIU Pioneers") because the huge rankings dictionary
  in the game object filled the 2500 character cut, so the members list never
  reached the LLM. Match sorting was fixed too (startTimeUtc sits inside the
  nested match object).
- ADD (v6): Questions about non-PCL games (Valorant, FIFA, Smash...) do not
  enter the live PCL path, RAG answers them. Otherwise general words like
  "team" pull them into PCL too, and the bot refuses because that game is not
  in the live data (Dec 1: "Who are in Valorant team?" -> Nuh uhhh, even
  though the roster is in the fact sheet).
- ADD (v7): Short admissions keywords are matched with word boundaries.
  Without it, "act" sends a "contact" question to the admissions page, and
  the bot refuses because esports contact info is not there (Dec 1).
  "tryout" alone counts as a joining question (otherwise "What are the
  tryout requirements?" goes down the wrong path because of "requirement" in
  admissions). The PCL router was split in two: specific (CoD/LoL/PCL name)
  first, general (record, match, score) after. Otherwise the word "score"
  pulls ACT/SAT questions into PCL too, and the bot refuses because there is
  no ACT in the live data.
- ADD (v8): All prompts are in English. The Turkish template made the model
  answer in Turkish (Dec 1: Felipe Maciel question). Refusal answers are now
  also reduced to a single sentence in code: the model cannot add its own
  sentence before the refusal.
- ADD (v9): All comments, docstrings, and identifiers are in English (Dec 1).
- ADD (v10): "How many players" questions are answered from the parsed roster
  data, not by the model (Dec 1). gemma3:4b refuses counting questions even
  when the data states the count ("Roster (7 players)"), so the code computes
  the count for PCL teams. The RAG template and the PCL prompt also point the
  model at the count in the data ("LoL (7)" means 7 players).
- ADD (v11): If a live path (PCL or admissions) refuses, the question falls
  through to RAG instead of returning the refusal (Dec 1). The admissions
  landing page has almost no substance in its text (about 3,500 characters,
  mostly navigation and hero text), so "Is there scholarship?" and "How can
  I apply?" refused even though the fact sheet has both answers. The fact
  sheet is the fallback layer, as designed.

Run (with venv active, from the project root):
    uvicorn api:app --port 8000
Health check: http://localhost:8000/health  ->  {"status": "ok"}
"""

import os
import re
import time
import json
import html as html_lib
from datetime import datetime
from zoneinfo import ZoneInfo
from urllib.request import Request, urlopen
from urllib.parse import quote
from dotenv import load_dotenv
import chromadb
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from llama_index.core import VectorStoreIndex, Settings, PromptTemplate
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

load_dotenv()

# 1) Settings — exactly the same as in chat.py
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
Settings.llm = Ollama(model="gemma3:4b", request_timeout=300.0)

# 2) Open the saved index — path and collection name must match build_index.py
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection("esports")
vector_store = ChromaVectorStore(chroma_collection=collection)
index = VectorStoreIndex.from_vector_store(vector_store)

# 3) Bot rules — same template as in chat.py
qa_template = PromptTemplate(
    "Context:\n---------------------\n{context_str}\n---------------------\n"
    "Answer using only this context. If it is not in the context, "
    "write exactly this sentence: 'Nuh uhhh, Prof. Griffin will cut points if I answer this random question.' "
    "Do not guess. Answer in English. "
    "If the question asks how many players a team has, use the number in "
    "parentheses after the team name, for example 'LoL (7)' means 7 players.\n"
    "Question: {query_str}\nAnswer: "
)
query_engine = index.as_query_engine(similarity_top_k=3, text_qa_template=qa_template)

REFUSAL_SENTENCE = "Nuh uhhh, Prof. Griffin will cut points if I answer this random question."  # must match the refusal sentence in the templates


def _refusal_only(text):
    """If the answer contains the refusal sentence, return ONLY that sentence (v8).

    The small model sometimes adds its own sentence before the refusal (a
    Turkish explanation, for example). A refusal answer must always be a
    single sentence.
    """
    if REFUSAL_SENTENCE in text:
        return REFUSAL_SENTENCE
    return text


def _fetch_json(url, headers=None):
    """Fetch JSON from a URL (urllib, no extra dependencies)."""
    request = Request(url, headers=headers or {"User-Agent": "Mozilla/5.0 (OC Esports chatbot)"})
    with urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8", errors="ignore"))


def _is_esports_join_question(question):
    """Is this a question about joining esports (tryout / join / apply + esports)?

    These questions must go to RAG: the admissions page has no esports
    application info, and the PCL data has no joining info, so both would
    refuse. The answer comes from the "How to join" section of the fact
    sheet (director email + oc.edu/apply).
    """
    s = question.lower()
    # "tryout" alone is an esports question (v7): "What are the tryout
    # requirements?" went down the wrong path because of "requirement" in
    # admissions.
    if "tryout" in s:
        return True
    joining = any(k in s for k in ("join", "apply", "sign up", "signup"))
    mentions_esports = any(k in s for k in ("esport", "team", "lol", "cod", "call of duty", "league of legends"))
    return joining and mentions_esports


# 4) Live admissions fetch — an ADDITION to RAG, not a replacement
# When an admissions question comes in, the bot fetches the pages below live
# and bases its answer ONLY on the text of those pages (same Griffin rule).
# If a page cannot be fetched, it falls back to the normal RAG path. The list
# can be extended: find the tuition page URL on oc.edu and add it here.
ADMISSIONS_URLS = [
    "https://www.oc.edu/admissions/",
]
ADMISSIONS_KEYWORDS = [
    "admission", "apply", "application", "tuition", "scholarship",
    "deadline", "financial aid", "enroll", "requirement",
]
# Short words are matched only with word boundaries (v7): without it, "act"
# sends "contact", "activities", or "practice" down the admissions path;
# "fee" catches "feedback" and "feel"; "sat" catches "Saturday".
ADMISSIONS_WORD_BOUNDARY = [
    r"\bgpa\b", r"\bsat\b", r"\bact\b", r"\bcosts?\b", r"\bfees?\b",
]
_admissions_cache = {"text": None, "at": 0.0}
ADMISSIONS_CACHE_TTL = 3600  # seconds (1 hour)


def _fetch_page_text(url):
    """Fetch a page, drop script/style and HTML tags, return plain text."""
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (OC Esports chatbot)"})
    with urlopen(request, timeout=10) as response:
        raw = response.read().decode("utf-8", errors="ignore")
    raw = re.sub(r"<(script|style).*?</\1>", " ", raw, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html_lib.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def admissions_text():
    """Fetch the admissions pages (cached for 1 hour); None if none load."""
    now = time.time()
    if _admissions_cache["text"] and now - _admissions_cache["at"] < ADMISSIONS_CACHE_TTL:
        return _admissions_cache["text"]
    parts = []
    for url in ADMISSIONS_URLS:
        try:
            parts.append(_fetch_page_text(url))
        except Exception:
            continue
    if not parts:
        return None
    text = "\n\n".join(parts)[:6000]
    _admissions_cache["text"] = text
    _admissions_cache["at"] = now
    return text


def _is_admissions_question(question):
    if _is_esports_join_question(question):
        return False
    s = question.lower()
    if any(k in s for k in ADMISSIONS_KEYWORDS):
        return True
    return any(re.search(p, s) for p in ADMISSIONS_WORD_BOUNDARY)


# 5) Live PCL (LeagueSpot) fetch — tournament results and rosters
# PCL pages load with JavaScript (a plain HTML fetch returns an empty page),
# so the data comes from the LeagueSpot API. The bot calls the same API:
#   GET /leagues/byUrl?url=<team page>  -> league id
#   GET /teams/<id>                     -> team + roster (members)
#   GET /teams/<id>/matches             -> matches (past + future)
# No login is needed; the critical header is X-League-Id (without it the API
# says "team not found").
# v5: no raw JSON dump. Roster + matches are parsed in Python and the LLM
# gets clean lines. A match record looks like this:
# {"match": {...startTimeUtc, matchParticipants...}, "seasonName": ...}
# Date and score sit inside the nested object. A bye is a match with a single
# participant (CoD, Oct 30) or an opponent who forfeited (hasForfeited).
LEAGUESPOT_BASE = "https://api.leaguespot.gg/api/v1"
LEAGUE_ID_FALLBACK = "53015f28-5b33-4882-9f8b-16dcbb13deee"  # PlayVS College
PCL_TEAMS = {
    "cod": "8bab4e87-3120-4b74-a461-c3a3f25d4e0a",   # Call of Duty: Black Ops 7
    "lol": "622b866e-4d67-422c-9866-9ffdb48c2fe5",   # League of Legends
}
PCL_GENERAL_KEYWORDS = [
    "pcl", "match", "matches", "result", "results", "record", "standing",
    "standings", "playoff", "playoffs", "roster", "team", "score", "scores",
    "season",
]
ROSTER_KEYWORDS = [
    "roster", "players", "members", "who is in", "who's in", "who is on",
    "who's on", "who plays", "in the team", "on the team", "team members",
]
# OC games that are not in PCL. A question about them is answered by RAG (v6).
OTHER_GAMES = [
    "valorant", "fifa", "fortnite", "rocket league", "overwatch", "smash",
    "rainbow six", "apex", "splatoon", "beat saber",
]
_league_cache = {"id": None, "at": 0.0}
_pcl_cache = {}  # team key -> ((team, matches), time)
PCL_CACHE_TTL = 3600  # seconds (1 hour)


def _league_id():
    """Get the league id with byUrl (cached for 1 hour); fall back to the constant."""
    now = time.time()
    if _league_cache["id"] and now - _league_cache["at"] < PCL_CACHE_TTL:
        return _league_cache["id"]
    try:
        page = "https://esports.pcl.gg/teams/" + PCL_TEAMS["cod"]
        data = _fetch_json(LEAGUESPOT_BASE + "/leagues/byUrl?url=" + quote(page, safe=""))
        league_id = data["league"]["id"]
    except Exception:
        league_id = LEAGUE_ID_FALLBACK
    _league_cache["id"] = league_id
    _league_cache["at"] = now
    return league_id


def _pcl_headers():
    return {
        "User-Agent": "Mozilla/5.0 (OC Esports chatbot)",
        "Content-Type": "application/json",
        "X-App": "web",
        "X-Version": "20261105.16",
        "X-League-Id": _league_id(),
    }


def _pcl_data(key):
    """Fetch a team's raw roster + match data live (cached for 1 hour)."""
    now = time.time()
    if key in _pcl_cache and now - _pcl_cache[key][1] < PCL_CACHE_TTL:
        return _pcl_cache[key][0]
    team_id = PCL_TEAMS[key]
    try:
        headers = _pcl_headers()
        team = _fetch_json(f"{LEAGUESPOT_BASE}/teams/{team_id}", headers)
        matches = _fetch_json(f"{LEAGUESPOT_BASE}/teams/{team_id}/matches", headers)
    except Exception:
        return None
    data = (team, matches if isinstance(matches, list) else [])
    _pcl_cache[key] = (data, now)
    return data


def _roster_lines(team):
    """Build "gamerHandle (First L)" lines from the members list."""
    lines = []
    for member in (team or {}).get("members") or []:
        name = f"{member.get('firstName') or ''} {member.get('lastName') or ''}".strip()
        handle = member.get("gamerHandle") or member.get("username") or "?"
        lines.append(f"- {handle} ({name})" if name else f"- {handle}")
    return lines


def _match_lines(matches, team_id):
    """Turn matches into "date: vs Opponent, score W/L" lines (newest first).

    Returns: (lines, wins, losses, byes)
    currentState 3 = played; anything else is upcoming. A bye is a match with
    a single participant or an opponent who forfeited. Our own forfeit
    (hasForfeited on our side) counts as a loss, not a bye.
    """
    def _to_date(item):
        """Convert a match date to the America/Chicago day (the UTC day is off by one)."""
        raw = ((item.get("match") or {}).get("startTimeUtc") or "")
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt.astimezone(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d")
        except Exception:
            return raw[:10]
    ordered = sorted(matches, key=_to_date, reverse=True)
    lines = []
    wins = losses = byes = 0
    for item in ordered:
        match_data = item.get("match") or {}
        participants = match_data.get("matchParticipants") or []
        us = next((p for p in participants if p.get("teamId") == team_id), None)
        opponent = next((p for p in participants if p.get("teamId") != team_id), None)
        opponent_name = (opponent or {}).get("name") or "?"
        date = _to_date(item) or "?"
        suffix = f" (Best of {match_data.get('bestOf')})" if match_data.get("bestOf") else ""
        round_value = match_data.get("round")
        if isinstance(round_value, dict):  # round is an object: its name is in "name"
            round_value = round_value.get("name")
        suffix += f", {round_value}" if round_value else ""
        if match_data.get("currentState") != 3:
            lines.append(f"- {date}: vs {opponent_name} (upcoming){suffix}")
            continue
        if not opponent or opponent.get("hasForfeited"):
            byes += 1
            lines.append(f"- {date}: bye (no opponent / forfeit){suffix}")
            continue
        our_score = (us or {}).get("gameWins", 0)
        opponent_score = (opponent or {}).get("gameWins", 0)
        if us and us.get("isWinner"):
            wins += 1
            result = "won"
        else:
            losses += 1
            result = "lost"
        lines.append(f"- {date}: vs {opponent_name}, {our_score}-{opponent_score} {result}{suffix}")
    return lines, wins, losses, byes


def _team_text(key, roster_only=False):
    """Turn a team's roster (+ match) data into text for the LLM.

    If roster_only is True, ONLY the roster is sent (no match data), so the
    LLM does not mistake opponent team names in the matches for the roster
    (Dec 1 bug).
    """
    data = _pcl_data(key)
    if not data:
        return None
    team, matches = data
    game = (team.get("game") or {}).get("name") or ""
    season = matches[0].get("seasonName") if matches else ""
    header = f"Team: {team.get('name')} ({game})" + (f", {season}" if season else "")
    roster = _roster_lines(team)
    text = header + f"\nRoster ({len(roster)} players):\n" + "\n".join(roster)
    if roster_only:
        return text
    match_lines, w, l, byes = _match_lines(matches, PCL_TEAMS[key])
    record = f"{w}W-{l}L" + (f" + {byes} bye" if byes else "")
    text += f"\n\nRecord: {record}\nMatches, newest first:\n" + "\n".join(match_lines)
    return text


def _is_roster_question(question):
    """Is this a roster question ("Who is in the team?", "roster", "players"...)?"""
    s = question.lower()
    return any(k in s for k in ROSTER_KEYWORDS)


PCL_TEAM_LABELS = {"cod": "Call of Duty", "lol": "League of Legends"}


def _how_many_players_question(question):
    """'How many players' + a PCL team name -> that team's key list (v10).

    The small model refuses counting questions even when the data states the
    count ("Roster (7 players)"), so the count is computed from the parsed
    live roster instead of guessed by the model. Returns None for other
    "how many players" questions (other games, whole program), which go to
    RAG and use the counts in the fact sheet.
    """
    s = question.lower()
    if "how many" not in s or "player" not in s:
        return None
    if "call of duty" in s or re.search(r"\bcod\b", s):
        return ["cod"]
    if "league of legends" in s or re.search(r"\blol\b", s):
        return ["lol"]
    if "pcl" in s:
        return ["cod", "lol"]
    return None


def _pcl_specific_teams(question):
    """Return the PCL teams named in the question (CoD/LoL/PCL) (v7)."""
    if _is_esports_join_question(question):
        return []
    s = question.lower()
    if "call of duty" in s or re.search(r"\bcod\b", s):
        return ["cod"]
    if "league of legends" in s or re.search(r"\blol\b", s):
        return ["lol"]
    if "pcl" in s:
        return ["cod", "lol"]
    return []


def _is_pcl_general_question(question):
    """Is this a general PCL question (record, match, score...) (v7)?

    False for admissions questions (for example ACT/SAT scores) or questions
    about non-PCL games (Valorant, FIFA...). Otherwise words like "score"
    pull ACT questions into PCL too, and the bot refuses because there is no
    ACT in the live data.
    """
    if _is_esports_join_question(question):
        return False
    s = question.lower()
    if any(k in s for k in OTHER_GAMES) or re.search(r"\br6\b", s) or re.search(r"\brl\b", s):
        return False
    if _is_admissions_question(question):
        return False
    return any(k in s for k in PCL_GENERAL_KEYWORDS)


app = FastAPI(title="OC Esports Chatbot API")

# The Vite dev server (5173) and Express (3000) reach this API directly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: Question):
    # 0) "How many players" + PCL team: answer the count from the live roster
    # (v10). The model refuses counting questions, so the count is computed
    # here and the names are listed. If the API is down, fall through to the
    # normal flow (RAG answers from the fact sheet).
    count_teams = _how_many_players_question(req.question)
    if count_teams:
        sentences = []
        sources = []
        ok = True
        for key in count_teams:
            data = _pcl_data(key)
            if not data:
                ok = False
                break
            team, matches = data
            roster = _roster_lines(team)
            names = ", ".join(line[2:] for line in roster)
            label = PCL_TEAM_LABELS[key]
            sentences.append(
                f"There are {len(roster)} players in the {label} team: {names}."
            )
            sources.append(f"https://esports.pcl.gg/teams/{PCL_TEAMS[key]}")
        if ok:
            return {"answer": " ".join(sentences), "sources": sources}
    # 1) PCL question: fetch live from the LeagueSpot API (before RAG)
    # Specific first (CoD/LoL/PCL name), then general (record, match, score).
    # The general check runs after, so it does not pull admissions questions
    # into PCL (v7).
    teams = _pcl_specific_teams(req.question)
    if not teams and _is_pcl_general_question(req.question):
        teams = ["cod", "lol"]
    if teams:
        roster_only = _is_roster_question(req.question)
        parts = []
        for key in teams:
            text = _team_text(key, roster_only)
            if text:
                parts.append(text)
        if parts:
            data = "\n\n".join(parts)
            prompt = (
                "Answer using the live team data below. "
                "For roster questions, use only the Roster section; "
                "opponent team names in the matches are not the roster. "
                "The Roster header already states the player count, for example "
                "'Roster (7 players)'. If the question asks how many players a "
                "team has, answer with that number. "
                "If it is not in the data, write exactly this sentence: "
                "'Nuh uhhh, Prof. Griffin will cut points if I answer this random question.' "
                "Do not guess. Report scores and dates exactly as in the data. Answer in English.\n\n"
                f"Data:\n{data}\n\n"
                f"Question: {req.question}\nAnswer: "
            )
            text = _refusal_only(str(Settings.llm.complete(prompt)))
            if text != REFUSAL_SENTENCE:
                sources = [f"https://esports.pcl.gg/teams/{PCL_TEAMS[a]}" for a in teams]
                return {"answer": text, "sources": sources}
            # Live data did not have the answer: fall through to RAG (below, v11)
        # If the API could not be reached, fall through to the normal RAG path (below)
    # 2) Admissions question: answer from the live page (before RAG)
    if _is_admissions_question(req.question):
        page = admissions_text()
        if page:
            prompt = (
                "Answer using the page text below. "
                "If it is not on the page, write exactly this sentence: "
                "'Nuh uhhh, Prof. Griffin will cut points if I answer this random question.' "
                "Do not guess. Answer in English.\n\n"
                f"Page text:\n{page}\n\n"
                f"Question: {req.question}\nAnswer: "
            )
            text = _refusal_only(str(Settings.llm.complete(prompt)))
            if text != REFUSAL_SENTENCE:
                return {"answer": text, "sources": ADMISSIONS_URLS}
            # Page did not have the answer: fall through to RAG (below, v11)
        # If the page could not be fetched, fall through to the normal RAG path (below)
    # 3) Normal RAG path (unchanged)
    answer = query_engine.query(req.question)
    text = _refusal_only(str(answer))
    # FIFA check: same code check as in chat.py
    if "fifa" in req.question.lower():
        text = "JP, I know this question would come. You did so well.\n\n" + text
    sources = [n.get_content()[:120] + "..." for n in answer.source_nodes]
    return {"answer": text, "sources": sources}
