export function initUI({ socket, appendChatMessage, appendLog, setStatusMessage, updateOrbState }) {
  const sendButton = document.getElementById('btn-send');
  const chatInput = document.getElementById('chat-input');
  const statusElement = document.getElementById('footer-status');
  const orbState = document.getElementById('orb-state');

  sendButton.addEventListener('click', () => {
    const text = chatInput.value.trim();
    if (!text) {
      return;
    }

    if (!socket.isConnected()) {
      appendLog('Please connect before sending commands.');
      setStatusMessage('Disconnected');
      return;
    }

    const payload = {
      type: 'text_message',
      content: text,
      session_id: 'hud_session',
    };

    appendChatMessage('YOU', text, 'outgoing');
    appendLog(`Sending text command: ${text}`);
    setStatusMessage('Sending command');
    socket.sendJson(payload);
    chatInput.value = '';
  });

  socket.on('pong', () => {
    appendLog('WebSocket heartbeat received.');
  });

  socket.on('status', payload => {
    setStatusMessage(`State: ${payload.state}`);
    if (payload.state) {
      updateOrbState(payload.state);
    }
  });

  socket.on('transcription_result', payload => {
    appendLog(`Transcription: ${payload.text}`);
    appendChatMessage('YOU (VOICE)', payload.text, 'outgoing');
    updateOrbState('Transcribing');
  });

  socket.on('ai_response', payload => {
    appendChatMessage('JARVIS', payload.text, 'incoming');
    appendLog('Received text response from AI.');
    setStatusMessage('Response received');
    updateOrbState('idle');
  });

  socket.on('audio_response', payload => {
    appendChatMessage('JARVIS', payload.text, 'incoming');
    appendLog('Received voice response from AI.');
    setStatusMessage('Response received');
    updateOrbState('idle');
    if (payload.audio_url) {
      const audio = new Audio(payload.audio_url);
      audio.play().catch(err => {
        appendLog(`Audio playback error: ${err.message}`);
      });
    }
  });

  socket.on('error', payload => {
    appendChatMessage('ERROR', payload.error || 'Unknown error', 'incoming');
    appendLog(`Error: ${payload.error || 'Unknown'}`);
    setStatusMessage('Error reported');
  });

  socket.on('ws_closed', () => {
    appendLog('WebSocket connection closed.');
    setStatusMessage('Disconnected');
  });

  socket.on('default', payload => {
    appendLog(`Unhandled payload: ${JSON.stringify(payload)}`);
  });

  setStatusMessage('Ready');
}

export function appendChatMessage(author, text, type = 'incoming') {
  const chatBox = document.getElementById('chat-box');
  const message = document.createElement('div');
  message.className = `chat-message ${type}`;
  message.innerHTML = `<span class="chat-author">${author}</span><p>${text}</p>`;
  chatBox.appendChild(message);
  chatBox.scrollTop = chatBox.scrollHeight;
}

export function appendLog(message) {
  const logStream = document.getElementById('log-stream');
  const item = document.createElement('div');
  item.className = 'log-item';
  item.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
  logStream.appendChild(item);
  logStream.scrollTop = logStream.scrollHeight;
}

export function setStatusMessage(message) {
  const footerStatus = document.getElementById('footer-status');
  footerStatus.textContent = message;
}

export function updateOrbState(state) {
  const orbLabel = document.getElementById('orb-state');
  if (orbLabel) {
    orbLabel.textContent = state.charAt(0).toUpperCase() + state.slice(1);
  }
}