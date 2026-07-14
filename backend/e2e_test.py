"""Quick test with Neo4j now working — test semantic facts + conflict."""
import httpx
import time

BASE = "http://127.0.0.1:8000"

# Login
r = httpx.post(f"{BASE}/api/user/login", json={"username": "neo4j_test_user"}, timeout=30)
uid = r.json()["user_id"]
print(f"User: {uid}")

# Message 1: Facts that should create semantic triples
r1 = httpx.post(f"{BASE}/api/chat/send", json={
    "user_id": uid,
    "message": "My name is Varun. I live in Bangalore and I work at Google as a software engineer."
}, timeout=60)
sid = r1.json()["session_id"]
print(f"Response 1: {r1.json()['response'][:150]}...")

# Wait for extraction
print("Waiting 15s for memory extraction...")
time.sleep(15)

# Check memories
r3 = httpx.post(f"{BASE}/api/memories/list", json={"user_id": uid}, timeout=30)
mem = r3.json()
print(f"\n--- Stored Memories ---")
print(f"Episodic: {len(mem.get('episodic', []))}")
print(f"Semantic: {len(mem.get('semantic', []))}")
for s in mem.get("semantic", []):
    print(f"  ({s['subject']}) --[{s['predicate']}]--> ({s['object']})")
print(f"Profile: {'Yes' if mem.get('profile') else 'No'}")
print(f"Goals: {len(mem.get('goals', []))}")

# Message 2: Contradicting fact — should trigger conflict resolution
print("\n--- Sending contradicting fact ---")
r2 = httpx.post(f"{BASE}/api/chat/send", json={
    "user_id": uid,
    "session_id": sid,
    "message": "Actually I just moved to Mumbai and I switched to working at Microsoft."
}, timeout=60)
print(f"Response 2: {r2.json()['response'][:200]}...")

print("Waiting 15s for conflict resolution...")
time.sleep(15)

# Check updated memories
r4 = httpx.post(f"{BASE}/api/memories/list", json={"user_id": uid}, timeout=30)
mem2 = r4.json()
print(f"\n--- Updated Memories ---")
print(f"Semantic: {len(mem2.get('semantic', []))}")
for s in mem2.get("semantic", []):
    print(f"  ({s['subject']}) --[{s['predicate']}]--> ({s['object']})")

# Message 3: Ask what it remembers
r5 = httpx.post(f"{BASE}/api/chat/send", json={
    "user_id": uid,
    "session_id": sid,
    "message": "What do you know about where I live and work?"
}, timeout=60)
print(f"\nResponse 3 (memory recall): {r5.json()['response'][:400]}")
