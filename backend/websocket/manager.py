"""
JARVIS WebSocket Connection Manager
====================================
Manages real-time bidirectional WebSocket connections with clients.

Design Decisions:
- Connection Registry: Tracks active connections using client IDs.
- Broadcast System: Allows sending system metrics to all connected clients (used for system monitoring updates).
- Targeted Delivery: Sends specific messages, transcription updates, or audio playbacks to a single client.
- Heartbeat/Cleanup: Safely handles disconnects without leaking memory or file descriptors.
"""

import json
import logging
from typing import Dict, Any, List
from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger("jarvis.websocket")


class ConnectionManager:
    """
    Registry for active WebSocket connections.
    Provides methods to connect, disconnect, send messages, and broadcast data.
    """

    def __init__(self) -> None:
        # Maps client_id to their active WebSocket connection
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str) -> None:
        """
        Accepts a new WebSocket connection and registers it.
        """
        await websocket.accept()
        self.active_connections[client_id] = websocket
        logger.info(f"[WS] Client {client_id} connected. Total connections: {len(self.active_connections)}")

    def disconnect(self, client_id: str) -> None:
        """
        Unregisters a WebSocket connection.
        """
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info(f"[WS] Client {client_id} disconnected. Total connections: {len(self.active_connections)}")

    async def send_personal_message(self, message: Dict[str, Any], client_id: str) -> bool:
        """
        Sends a JSON message to a specific client.
        Returns True if successful, False if the client is unreachable.
        """
        websocket = self.active_connections.get(client_id)
        if not websocket:
            logger.warning(f"[WS] Send failed: Client {client_id} not connected.")
            return False

        try:
            await websocket.send_json(message)
            return True
        except Exception as e:
            logger.error(f"[WS] Error sending message to client {client_id}: {e}")
            self.disconnect(client_id)
            return False

    async def broadcast(self, message: Dict[str, Any]) -> None:
        """
        Broadcasts a JSON message to all connected clients.
        Automatically cleans up disconnected clients if sending fails.
        """
        disconnected_clients: List[str] = []

        # We copy the keys to avoid dictionary size modification during iteration
        for client_id, websocket in list(self.active_connections.items()):
            try:
                await websocket.send_json(message)
            except Exception as e:
                logger.error(f"[WS] Broadcast failed for client {client_id}: {e}")
                disconnected_clients.append(client_id)

        # Clean up dead connections
        for client_id in disconnected_clients:
            self.disconnect(client_id)


# Global WebSocket manager singleton
ws_manager = ConnectionManager()
