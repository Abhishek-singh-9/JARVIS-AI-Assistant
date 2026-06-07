export class JarvisSocket {
  constructor() {
    this.ws = null;
    this.handlers = {};
  }

  isConnected() {
    return this.ws && this.ws.readyState === WebSocket.OPEN;
  }

  connect() {
    return new Promise((resolve, reject) => {
      if (this.isConnected()) {
        resolve();
        return;
      }

      const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const baseUrl = `${protocol}://${window.location.host}/ws/jarvis`;
      this.ws = new WebSocket(baseUrl);

      this.ws.addEventListener('open', () => {
        this._sendPing();
        resolve();
      });

      this.ws.addEventListener('message', event => {
        try {
          const payload = JSON.parse(event.data);
          this._dispatch(payload);
        } catch (error) {
          console.warn('Malformed WS payload', error);
        }
      });

      this.ws.addEventListener('close', () => {
        this._dispatch({ type: 'ws_closed' });
      });

      this.ws.addEventListener('error', error => {
        reject(error);
      });
    });
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  sendJson(message) {
    if (!this.isConnected()) {
      throw new Error('WebSocket is not connected');
    }

    this.ws.send(JSON.stringify(message));
  }

  on(eventType, callback) {
    this.handlers[eventType] = callback;
  }

  _dispatch(payload) {
    const handler = this.handlers[payload.type];
    if (handler) {
      handler(payload);
      return;
    }

    if (this.handlers.default) {
      this.handlers.default(payload);
    }
  }

  _sendPing() {
    if (!this.isConnected()) {
      return;
    }
    this.sendJson({ type: 'ping' });
    setTimeout(() => this._sendPing(), 25000);
  }
}
