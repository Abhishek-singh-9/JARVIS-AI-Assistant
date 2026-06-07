import { initUI, setStatusMessage, appendChatMessage, updateOrbState, appendLog } from './ui.js';
import { JarvisSocket } from './websocket.js';
import { initVoiceControls } from './voice.js';

const socket = new JarvisSocket();

function initApp() {
  initUI({ socket, appendChatMessage, appendLog, setStatusMessage, updateOrbState });
  initVoiceControls(socket, appendLog, setStatusMessage);

  const connectButton = document.getElementById('btn-connect');
  connectButton.addEventListener('click', async () => {
    if (socket.isConnected()) {
      socket.disconnect();
      connectButton.textContent = 'CONNECT';
      setStatusMessage('Disconnected');
      appendLog('WebSocket disconnected.');
      return;
    }

    try {
      await socket.connect();
      connectButton.textContent = 'DISCONNECT';
      setStatusMessage('Connected');
      appendLog('WebSocket connected.');
    } catch (error) {
      appendLog(`Connection failed: ${error.message}`);
      setStatusMessage('Connection error');
    }
  });
}

window.addEventListener('DOMContentLoaded', initApp);
