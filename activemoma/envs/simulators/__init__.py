# import all environments here to register them!
from activemoma.envs.base import list_envs, register_env


try:
    from .r1pro_b1k import R1ProBehaviourLowLevel
    register_env("r1pro_b1k_low_level", R1ProBehaviourLowLevel)
except Exception:
    print("R1Pro not installed!")
