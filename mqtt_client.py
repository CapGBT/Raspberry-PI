"""
MQTT client module for publishing vehicle count events to HiveMQ Cloud.
Handles TLS/SSL connection and reconnection logic.
Only publishes +1 (entry) or -1 (exit) events.
"""

import json
import ssl
import paho.mqtt.client as mqtt


class ParkingMQTTClient:
    """
    MQTT client configured for HiveMQ Cloud Serverless with TLS.
    Publishes vehicle entry/exit events to the topic: lots/{lot_id}/delta
    """

    def __init__(self, broker, port, username, password, lot_id, pi_id):
        self.lot_id = lot_id
        self.pi_id = pi_id
        self.topic = f"lots/{lot_id}/delta"
        self.connected = False

        self.client = mqtt.Client(protocol=mqtt.MQTTv5)
        self.client.username_pw_set(username, password)

        #TLS/SSL for HiveMQ Cloud
        self.client.tls_set(tls_version=ssl.PROTOCOL_TLS_CLIENT)

        #Callbacks
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

        #Connect
        print(f"[MQTT] Connecting to {broker}:{port}...")
        self.client.connect(broker, port)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0:
            self.connected = True
            print(f"[MQTT] Connected to broker")
            print(f"[MQTT] Publishing to topic: {self.topic}")
        else:
            self.connected = False
            print(f"[MQTT] Connection failed with code {rc}")

    def _on_disconnect(self, client, userdata, rc, properties=None, reasonCode=None):
        self.connected = False
        if rc != 0:
            print(f"[MQTT] Unexpected disconnect (code {rc}), will auto-reconnect...")

    def publish_event(self, delta):
        """
        Publish a single vehicle event as JSON.

        Args:
            delta: +1 for entry, -1 for exit.
        """
        if not self.connected:
            print(f"[MQTT] Not connected, skipping publish (delta: {delta:+d})")
            return

        payload = json.dumps({"delta": delta, "pi": self.pi_id})
        result = self.client.publish(self.topic, payload, qos=1)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            event_type = "ENTRY" if delta > 0 else "EXIT"
            print(f"[MQTT] Published {event_type} ({delta:+d}) to {self.topic}")
        else:
            print(f"[MQTT] Failed to publish (error code: {result.rc})")

    def publish_heartbeat(self):
        """Publish a heartbeat so the backend knows this Pi is alive."""
        if self.connected:
            heartbeat_topic = f"lots/{self.lot_id}/heartbeat"
            self.client.publish(heartbeat_topic, "alive", qos=0)

    def disconnect(self):
        """Clean shutdown."""
        self.client.loop_stop()
        self.client.disconnect()
        print("[MQTT] Disconnected")