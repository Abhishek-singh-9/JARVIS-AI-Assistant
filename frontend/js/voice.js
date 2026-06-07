export function initVoiceControls(socket, appendLog, setStatusMessage) {
  const recordButton = document.getElementById('btn-record');
  const stopButton = document.getElementById('btn-stop');
  const voiceState = document.getElementById('voice-state');

  let recorder = null;
  let audioChunks = [];

  recordButton.addEventListener('click', async () => {
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      appendLog('Voice recording not supported in this browser.');
      setStatusMessage('Voice unsupported');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recorder = new MediaRecorder(stream);
      audioChunks = [];

      recorder.addEventListener('dataavailable', event => {
        if (event.data.size > 0) {
          audioChunks.push(event.data);
        }
      });

      recorder.addEventListener('stop', async () => {
        const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
        const base64Data = await blobToBase64(audioBlob);
        const payload = {
          type: 'audio_input',
          data: base64Data,
          format: 'webm',
          session_id: 'hud_session',
        };

        appendLog('Captured voice input. Sending to pipeline...');
        setStatusMessage('Sending audio');
        socket.sendJson(payload);
      });

      recorder.start();
      voiceState.textContent = 'recording';
      setStatusMessage('Recording');
      appendLog('Microphone recording started.');
    } catch (error) {
      appendLog(`Microphone error: ${error.message}`);
      setStatusMessage('Record failed');
    }
  });

  stopButton.addEventListener('click', () => {
    if (recorder && recorder.state === 'recording') {
      recorder.stop();
      voiceState.textContent = 'processing';
      setStatusMessage('Processing audio');
      appendLog('Recording stopped. Processing...');
    }
  });
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result.split(',')[1]);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}
