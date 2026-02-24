import paho.mqtt.client as mqtt
import ssl
import time

BROKER = "1778b8de442045ada9e3bf18178e1da8.s1.eu.hivemq.cloud"
PORT = 8883
USERNAME = "pi_sensor"
PASSWORD = "S3cureSens0rP@ssword"
TOPIC = "lots/lot_1/delta"
PI_ID = 1

def on_connect(client, userdata, flags, rc, properties):
        if rc == 0:
                print(f"Connected to HiveMQ Cloud!")
                client.subscribe(TOPIC)
                print(f"Subscribed to topic '{TOPIC}'")
                for i in range(10):
                        client.publish(TOPIC, "{\"delta\":+1, \"pi\"," + str(PI_ID) + "}", qos=1)
        else:
                print(f"COnnection failed: '{rc}'")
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