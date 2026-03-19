# Raspberry PI

Essentially a code template that will be on every Raspberry PI. There is requiremnts.txt that list all dependacnies that need to be installed. When configureing each PI, a .env file will need to created. There is a template.env that contains all information that you will need. We still need to find the correct coordiantes for thge polygons for real world testing, and also make sure that this works on the PI. So far, Mock mode has worked very well on my PC.
Make sure to run:

pip install -r requirements.txt
## I would recommend creating a python enviroment for any dependancies:
python -m venv venv

.\venv\Scripts\activate
