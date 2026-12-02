<script setup>
import { ref, nextTick } from "vue";

const messages = ref([
  {
    role: "bot",
    text: "Hi! I'm the OC Esports chatbot. Ask me about teams, tryouts, scholarships, or practice times.",
  },
]);
const input = ref("");
const loading = ref(false);
const box = ref(null);

async function send() {
  const q = input.value.trim();
  if (!q || loading.value) return;
  messages.value.push({ role: "user", text: q });
  input.value = "";
  loading.value = true;
  await nextTick();
  box.value.scrollTop = box.value.scrollHeight;
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    });
    const data = await r.json();
    messages.value.push({ role: "bot", text: data.answer || "Could not get an answer." });
  } catch (e) {
    messages.value.push({
      role: "bot",
      text: "Could not reach the server — is the Python API running? (uvicorn, port 8000)",
    });
  } finally {
    loading.value = false;
    await nextTick();
    box.value.scrollTop = box.value.scrollHeight;
  }
}
</script>

<template>
  <div class="page">
    <header>
      <h1>OC Esports Chatbot</h1>
      <p>Oklahoma Christian University — Answers your Esports questions</p>
    </header>
    <div class="chat" ref="box">
      <div v-for="(m, i) in messages" :key="i" :class="['msg', m.role]">
        {{ m.text }}
      </div>
      <div v-if="loading" class="msg bot">...</div>
    </div>
    <form class="input-row" @submit.prevent="send">
      <input v-model="input" placeholder="Ask a question... (e.g. Who is the director?)" />
      <button type="submit" :disabled="loading">Send</button>
    </form>
    <p class="hint">
      Example questions: "Who is the director?" · "Tell me about FIFA" · "What are the
      tryout requirements?"
    </p>
  </div>
</template>

<style>
* {
  box-sizing: border-box;
}
body {
  margin: 0;
  font-family: system-ui, -apple-system, sans-serif;
  background: #f4f4f5;
}
.page {
  max-width: 720px;
  margin: 0 auto;
  padding: 24px 16px;
  display: flex;
  flex-direction: column;
  height: 100vh;
}
header h1 {
  margin: 0;
  font-size: 24px;
}
header p {
  margin: 4px 0 16px;
  color: #666;
}
.chat {
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 8px 0;
}
.msg {
  max-width: 80%;
  padding: 10px 14px;
  border-radius: 12px;
  white-space: pre-wrap;
  line-height: 1.5;
}
.msg.user {
  align-self: flex-end;
  background: #7c1d2e;
  color: #fff;
}
.msg.bot {
  align-self: flex-start;
  background: #fff;
  border: 1px solid #e4e4e7;
}
.input-row {
  display: flex;
  gap: 8px;
  margin-top: 12px;
}
.input-row input {
  flex: 1;
  padding: 10px 12px;
  font-size: 16px;
  border: 1px solid #d4d4d8;
  border-radius: 8px;
}
.input-row button {
  padding: 10px 18px;
  font-size: 16px;
  background: #7c1d2e;
  color: #fff;
  border: none;
  border-radius: 8px;
  cursor: pointer;
}
.input-row button:disabled {
  opacity: 0.6;
  cursor: default;
}
.hint {
  color: #888;
  font-size: 13px;
  margin: 8px 0 0;
}
</style>
