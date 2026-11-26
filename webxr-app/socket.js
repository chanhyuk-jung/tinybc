export class ReconnectingWebSocket {
  constructor(url) {
    this.url = url;
    this.ws = null;
    this.maxAttempts = 10;
    this.attempt = 0;
    this.keepAliveTimer = null;
    this.connect();
  }

  connect() {
    this.ws = new WebSocket(this.url);

    this.ws.onopen = () => {
      this.attempt = 0;

      this.keepAliveTimer = setInterval(() => {
        this.send(
          JSON.stringify({ type: "ping", time: performance.timeOrigin + performance.now() }),
        );
      }, 30000);
    };

    this.ws.onclose = (event) => {
      if (event.code === 1000) {
        return;
      }

      this.reconnect();
      if (this.keepAliveTimer !== null) {
        clearInterval(this.keepAliveTimer);
      }
    };

    this.ws.onerror = (err) => {
      console.error("WebSocket error:", err);
      this.ws.close();
    };
  }

  close(code, reason) {
    this.ws.close(code, reason);
  }

  addEventListener(event, fn) {
    this.ws.addEventListener(event, fn);
  }

  reconnect() {
    if (this.attempt >= this.maxAttempts) {
      console.error("Max reconnection attempts reached.");
      return;
    }

    const delay = this.getBackoffDelay(this.attempt);

    setTimeout(() => {
      this.attempt++;
      this.connect();
    }, delay);
  }

  getBackoffDelay(attempt) {
    const base = 500; // 0.5 second
    const max = 30000; // 30 seconds
    const jitter = Math.random() * 1000;
    return Math.min(base * 2 ** attempt + jitter, max);
  }

  send(data) {
    if (this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(data);
    }
  }
}
