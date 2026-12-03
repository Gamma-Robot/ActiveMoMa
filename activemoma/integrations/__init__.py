from .base_api import list_apis, register_api

try:
    from .r1pro.control import R1ProControlApi
    from .r1pro.skills import R1ProSkillApi
    register_api("R1ProControlApi", lambda env: R1ProControlApi(env, use_sam3=True))
    register_api("R1ProSkillApi", lambda env: R1ProSkillApi(env, use_sam3=True))
except ImportError:
    print("R1Pro not installed, skipping R1Pro APIs")
