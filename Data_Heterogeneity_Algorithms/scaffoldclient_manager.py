import threading
from typing import Dict, List, Optional, Tuple, Union
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy

class ScaffoldClientManager(ClientManager):
    def __init__(self):
        self.clients: Dict[str, ClientProxy] = {}
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

    def num_available(self) -> int:
        with self.lock:
            return len(self.clients)

    def register(self, client: ClientProxy) -> bool:
        with self.condition:
            self.clients[client.cid] = client
            self.condition.notify_all()
            return True

    def unregister(self, client: ClientProxy) -> None:
        with self.lock:
            if client.cid in self.clients:
                del self.clients[client.cid]

    def all(self) -> Dict[str, ClientProxy]:
        with self.lock:
            return dict(self.clients)

    def wait_for(self, num_clients: int, timeout: int) -> bool:
        with self.condition:
            return self.condition.wait_for(
                lambda: len(self.clients) >= num_clients,
                timeout=timeout
            )

    def sample(
            self,
            num_clients: int,
            min_num_clients: Optional[int] = None,
            criterion: Optional[object] = None,
    ) -> List[ClientProxy]:
        # Wait until the required number of clients are available (with timeout)
        timeout_seconds = 60  # You can adjust this timeout
        ready = self.wait_for(num_clients, timeout_seconds)

        if not ready:
            raise TimeoutError(f"Timeout: Only {len(self.clients)} clients available, but {num_clients} required.")

        with self.lock:
            selected_cids = list(self.clients.keys())[:num_clients]
            return [self.clients[cid] for cid in selected_cids]
