# client_manager.py

from typing import Dict, Optional, List
from flwr.server.client_proxy import ClientProxy
from flwr.server.client_manager import ClientManager
import threading
import time

class EnhancedClientManager(ClientManager):
    """Enhanced client manager with better logging and client handling."""
    
    def __init__(self):
        super().__init__()
        self.clients: Dict[str, ClientProxy] = {}
        self.lock = threading.Lock()
        self.client_history: List[str] = []
        
    def num_available(self) -> int:
        """Return the number of available clients."""
        with self.lock:
            return len(self.clients)
    
    def register(self, client: ClientProxy) -> bool:
        """Register a client."""
        with self.lock:
            self.clients[client.cid] = client
            self.client_history.append(f"REGISTER:{client.cid}:{time.time()}")
            print(f"✅ Client {client.cid} registered. Total clients: {len(self.clients)}")
            return True
    
    def unregister(self, client: ClientProxy) -> None:
        """Unregister a client."""
        with self.lock:
            if client.cid in self.clients:
                del self.clients[client.cid]
                self.client_history.append(f"UNREGISTER:{client.cid}:{time.time()}")
                print(f"❌ Client {client.cid} unregistered. Total clients: {len(self.clients)}")
    
    def all(self) -> Dict[str, ClientProxy]:
        """Return all available clients."""
        with self.lock:
            return self.clients.copy()
    
    def sample(
        self,
        num_clients: int,
        min_num_clients: Optional[int] = None,
        criterion: Optional[object] = None,
    ) -> List[ClientProxy]:
        """Sample clients for federated learning round."""
        with self.lock:
            available_clients = list(self.clients.values())
            
            if min_num_clients and len(available_clients) < min_num_clients:
                print(f"⚠️  Not enough clients: {len(available_clients)} < {min_num_clients}")
                return []
            
            # Return requested number of clients (or all if fewer available)
            sampled = available_clients[:min(num_clients, len(available_clients))]
            client_ids = [c.cid for c in sampled]
            print(f"🎯 Sampled {len(sampled)} clients: {client_ids}")
            return sampled
    
    def wait_for(self, num_clients: int, timeout: int = 60) -> bool:
        """Wait for a minimum number of clients to connect."""
        print(f"⏳ Waiting for {num_clients} clients (timeout: {timeout}s)...")
        start_time = time.time()
        
        while self.num_available() < num_clients:
            if time.time() - start_time > timeout:
                print(f"⏰ Timeout waiting for clients. Only {self.num_available()}/{num_clients} connected.")
                return False
            
            print(f"⏳ Waiting... ({self.num_available()}/{num_clients} clients connected)")
            time.sleep(2)
        
        print(f"✅ Required clients connected! ({self.num_available()}/{num_clients})")
        return True
    
    def get_client_stats(self) -> Dict:
        """Get statistics about client connections."""
        with self.lock:
            return {
                "total_clients": len(self.clients),
                "client_ids": list(self.clients.keys()),
                "connection_history": self.client_history[-10:]  # Last 10 events
            }
    
    def print_status(self):
        """Print current client manager status."""
        stats = self.get_client_stats()
        print(f"\n📊 Client Manager Status:")
        print(f"   Connected clients: {stats['total_clients']}")
        print(f"   Client IDs: {stats['client_ids']}")
        if stats['connection_history']:
            print(f"   Recent events: {len(stats['connection_history'])}")