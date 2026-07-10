import asyncio
import sys
from unittest.mock import patch, MagicMock

sys.modules['litellm'] = MagicMock()
sys.modules['ray'] = MagicMock()
sys.modules['ray.serve'] = MagicMock()
sys.modules['redis'] = MagicMock()
sys.modules['redis.asyncio'] = MagicMock()
sys.modules['redis.exceptions'] = MagicMock()

from pydantic import BaseModel

from agentvault import Agent, tool
from agentvault.executors.ray import RayExecutor
from agentvault.state.memory import InMemoryStore
from agentvault.state.redis import RedisStore
from agentvault.state.base import StateStore
from agentvault.errors import ConfigurationError
from agentvault.tools.registry import ToolRegistry
from agentvault.llm.client import LLMClient

# Dummy setup for testing
class DummySchema(BaseModel):
    result: str

async def dummy_run_fn(*args, **kwargs):
    pass

async def test_ray_executor_serialization():
    # 1. Instantiate real RayExecutor
    executor = RayExecutor()
    
    # 2. Setup a real Agent (without tools, because RayExecutor rejects them in v1)
    agent = Agent(
        name="test_agent",
        model="gpt-4o",
        system_prompt="Test.",
        state_store=RedisStore("redis://localhost:6379"), # Must be distributed
        executor=executor,
    )
    
    # We will patch ray.remote to intercept the payload
    intercepted_payload = None
    
    def mock_ray_remote(fn):
        # Return a mock that intercepts `.remote(*args, **kwargs)`
        mock_wrapper = MagicMock()
        def intercept_remote(*args, **kwargs):
            nonlocal intercepted_payload
            intercepted_payload = {"args": args, "kwargs": kwargs, "fn": fn}
            # Return a mock ref
            mock_ref = MagicMock()
            mock_ref.future.return_value = asyncio.Future()
            mock_ref.future.return_value.set_result("done")
            return mock_ref
        mock_wrapper.remote = intercept_remote
        return mock_wrapper
        
    with patch("agentvault.executors.ray.ray.remote", new=mock_ray_remote):
        # We also need to patch _ensure_ray
        with patch.object(executor, "_ensure_ray"):
            await agent.run("test input")
            
    assert intercepted_payload is not None, "ray.remote was not called!"
    
    # Pickling the full args and kwargs just like Ray would (using pickle since cloudpickle is not available in sandbox)
    full_payload = intercepted_payload
    
    # Assert NO live heavy objects
    def assert_no_heavy_objects(obj):
        assert not isinstance(obj, Agent), "Agent instance leaked!"
        assert not isinstance(obj, ToolRegistry), "ToolRegistry instance leaked!"
        assert not isinstance(obj, LLMClient), "LLMClient instance leaked!"
        assert not isinstance(obj, StateStore), "StateStore instance leaked!"
        if isinstance(obj, dict):
            for v in obj.values():
                assert_no_heavy_objects(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                assert_no_heavy_objects(v)

    try:
        import cloudpickle
        pickled_payload = cloudpickle.dumps(full_payload)
        # Assert size constraint
        assert len(pickled_payload) < 10000, f"Payload size {len(pickled_payload)} exceeds 10KB. Something heavy was captured."
        deserialized = cloudpickle.loads(pickled_payload)
        assert_no_heavy_objects(deserialized)
    except ImportError:
        print("Skipping cloudpickle size assertion because it is not installed. Testing payload directly.")
        assert_no_heavy_objects(full_payload)

async def test_ray_executor_negative_control():
    executor = RayExecutor()
    with patch.object(executor, "_ensure_ray"):
        # Deliberately pass a live object
        live_store = InMemoryStore()
        
        raised = False
        try:
            await executor.execute(dummy_run_fn, state_store=live_store)
        except ConfigurationError as e:
            assert "only accepts primitive" in str(e)
            raised = True
        
        assert raised, "ConfigurationError was not raised when passing live object"

if __name__ == "__main__":
    asyncio.run(test_ray_executor_serialization())
    asyncio.run(test_ray_executor_negative_control())
    print("Tests passed!")
