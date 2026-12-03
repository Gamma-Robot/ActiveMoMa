__path__ = __import__("pkgutil").extend_path(__path__, __name__)  # the rest: activemoma/ of the repository

# import all environments here to register them!
import os

_QUIET = os.environ.get("ACTIVEMOMA_QUIET_MISSING") == "1"  # set by the Astribot run scripts
from activemoma.envs.base import list_envs, register_env


try:  # the Astribot S1 real robot: a msgpack server the Orin's client connects to, no simulator
    from .astribot_real import AstribotRealLowLevel
    register_env("astribot_real_low_level", AstribotRealLowLevel)
except Exception:
    print("Astribot real-robot low level not available!")
