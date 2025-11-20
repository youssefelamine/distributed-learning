from client_manager import CustomClientManager
from flwr.server.client_proxy import ClientProxy

class MockClient(ClientProxy):
    """Mock implementation of ClientProxy for testing ClientManager."""

    def __init__(self, cid: str):
        self.cid = cid

    def get_parameters(self, ins):
        return None  # Dummy return value

    def fit(self, ins):
        return None  # Dummy return value

    def evaluate(self, ins):
        return None  # Dummy return value

    def get_properties(self, ins):
        return None  # Dummy return value

    def reconnect(self, seconds=None):
        return None  # Dummy return value

# Create a test client manager instance
client_manager = CustomClientManager()

# ✅ Instantiate mock client
mock_client = MockClient(cid="client_1")
client_manager.register(mock_client)

# ✅ Verify registration
print("Total clients available:", client_manager.num_available())  # Should print 1

# ✅ Sample clients
sampled_clients = client_manager.sample(1)
print("Sampled Clients:", [client.cid for client in sampled_clients])  # Should print ["client_1"]

# ✅ Unregister the client and check again
client_manager.unregister(mock_client)
print("Clients after unregistering:", client_manager.num_available())  # Should print 0
