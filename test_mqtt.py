from dotenv import load_dotenv
import paho.mqtt.client as mqtt
import ssl
import time
import os

load_dotenv()

BROKER = os.environ["BROKER"]
PORT = int(os.environ["PORT"])
USERNAME = os.environ["MQTT_USERNAME"]
PASSWORD = os.environ["MQTT_PASSWORD"]
TOPIC = os.environ["TOPIC"]
PI_ID = int(os.environ["PI_ID"])

def on_connect(client, userdata, flags, rc, properties):
        if rc == 0:
                print(f"Connected to HiveMQ Cloud!")
                client.subscribe(TOPIC)
                print(f"Subscribed to topic '{TOPIC}'")
                for i in range(10):
                        client.publish(TOPIC, "{\"delta\":+1, \"pi\"," + str(PI_ID) + "}", qos=1)
        else:
                print(f"Connection failed: '{rc}'")
def on_message(client, userdata, msg):
        print(f"Recceived: '{msg.payload.decode()}' with topic: '{msg.topic}'")
        client.disconnect()
def on_disconnect(clinet, userdata, flags, rc, properties):
        print(f"Disconnected")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="PI_TEST", userdata=None, protocol=mqtt.MQTTv5)

client.tls_set(tls_version=ssl.PROTOCOL_TLS)
client.username_pw_set(USERNAME, PASSWORD)

client.on_connect = on_connect
client.on_message = on_message
client.on_disconnect = on_disconnect

print(f"Connecting to MQTT broker, Broker:'{BROKER}' PORT:'{PORT}'")
client.connect(BROKER, PORT)
client.loop_start()

time.sleep(15)
client.loop_stop()
