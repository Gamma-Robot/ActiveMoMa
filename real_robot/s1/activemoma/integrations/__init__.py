__path__ = __import__("pkgutil").extend_path(__path__, __name__)  # the rest: activemoma/ of the repository

import os
from .base_api import list_apis, register_api

try:  # the Astribot S1 real robot: the code API, and ActiveMoMa's eight tools for the student
    from .astribot.control import AstribotControlApi
    from .astribot.skills import AstribotSkillApi
    register_api("AstribotRealControlApi", AstribotControlApi)
    register_api("AstribotSkillApi", AstribotSkillApi)
except Exception:
    print("Astribot APIs not available!")