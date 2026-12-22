from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import math
import secrets
from typing import Dict, List, Optional, Sequence, Tuple, Union

BytesLike = Union[bytes, bytearray, memoryview]
P = 2**256 - 189
ZERO32 = b"\x00" * 32


def _bytes(value: Union[str, BytesLike], what: str) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"{what} must be str or bytes-like")


def _enc(*fields: bytes) -> bytes:
    """Injective length-prefixed encoding; lengths are bit lengths as in paper."""
    out = bytearray()
    for field in fields:
        if len(field) >= 2**61:
            raise ValueError("field too long")
        out.extend((len(field) * 8).to_bytes(8, "big"))
        out.extend(field)
    return bytes(out)


def _u64(n: int) -> bytes:
    if not 0 <= n < 2**64:
        raise ValueError("counter must fit in 64 bits")
    return n.to_bytes(8, "big")


def _identifier(value: Union[str, BytesLike]) -> bytes:
    """Canonical 256-bit document identifier using the paper's 0x80 padding."""
    raw = _bytes(value, "identifier")
    if len(raw) == 32:
        return raw
    if len(raw) > 31:
        raise ValueError("identifier must be at most 31 bytes (or exactly 32 bytes)")
    return raw + b"\x80" + b"\x00" * (31 - len(raw))


def _prf(key: bytes, domain: int, *fields: bytes) -> bytes:
    return hmac.new(key, bytes([domain]) + _enc(*fields), hashlib.sha256).digest()


def _hash(domain: int, *fields: bytes) -> bytes:
    return hashlib.sha256(bytes([domain]) + _enc(*fields)).digest()


def _xor(a: bytes, b: bytes) -> bytes:
    if len(a) != len(b):
        raise ValueError("XOR operands must have equal lengths")
    return bytes(x ^ y for x, y in zip(a, b))


def _mset(key: bytes, index: int, encrypted_id: bytes) -> int:
    digest = _prf(key, 0x07, _u64(index), encrypted_id)
    return int.from_bytes(digest, "big") % P


def _leaf(key: bytes, value: Optional[bytes]) -> bytes:
    if value is None:
        return _hash(0x14, b"sparse-empty-leaf")
    return _hash(0x14, b"sparse-leaf", key, value)


_EMPTY: List[bytes] = [_leaf(b"", None)]
for _ in range(256):
    _EMPTY.append(_hash(0x14, b"sparse-node", _EMPTY[-1], _EMPTY[-1]))


@dataclass(frozen=True)
class SparseProof:
    siblings: Tuple[bytes, ...]  # leaf to root, exactly 256 siblings
    value: Optional[bytes]


def _sparse_root(key: bytes, value: Optional[bytes], proof: SparseProof) -> bytes:
    if len(proof.siblings) != 256:
        raise ValueError("malformed sparse Merkle proof")
    node = _leaf(key, value)
    path = int.from_bytes(key, "big")
    for level, sibling in enumerate(proof.siblings):
        if len(sibling) != 32:
            raise ValueError("malformed Merkle sibling")
        if (path >> level) & 1:
            node = _hash(0x14, b"sparse-node", sibling, node)
        else:
            node = _hash(0x14, b"sparse-node", node, sibling)
    return node


class _SparseMerkleMap:
    """Sparse 256-level authenticated map, including authenticated absence."""

    def __init__(self) -> None:
        self.values: Dict[bytes, bytes] = {}
        self.nodes: Dict[Tuple[int, int], bytes] = {}

    @property
    def root(self) -> bytes:
        return self.nodes.get((256, 0), _EMPTY[256])

    def get(self, key: bytes) -> Optional[bytes]:
        return self.values.get(key)

    def proof(self, key: bytes) -> SparseProof:
        path = int.from_bytes(key, "big")
        siblings = []
        for level in range(256):
            siblings.append(self.nodes.get((level, (path >> level) ^ 1), _EMPTY[level]))
        return SparseProof(tuple(siblings), self.values.get(key))

    def set(self, key: bytes, value: Optional[bytes]) -> None:
        path = int.from_bytes(key, "big")
        if value is None:
            self.values.pop(key, None)
            node = _EMPTY[0]
        else:
            self.values[key] = value
            node = _leaf(key, value)
        self.nodes[(0, path)] = node
        for level in range(256):
            sibling = self.nodes.get((level, (path >> level) ^ 1), _EMPTY[level])
            if (path >> level) & 1:
                node = _hash(0x14, b"sparse-node", sibling, node)
            else:
                node = _hash(0x14, b"sparse-node", node, sibling)
            parent = path >> (level + 1)
            if node == _EMPTY[level + 1]:
                self.nodes.pop((level + 1, parent), None)
            else:
                self.nodes[(level + 1, parent)] = node


@dataclass
class KeywordState:
    count: int = -1
    epoch: int = 0
    queried: bool = False
    digest: int = 0


@dataclass
class ClientState:
    key_s: bytes
    key_h: bytes
    capacity: int
    fp_rate: float
    m: int
    k: int
    keywords: Dict[bytes, KeywordState]
    root_bf: bytes
    root_w: bytes


class Server:
    """Cloud-side in-memory Tset and Bloom filter; intentionally untrusted."""

    def __init__(self, bit_count: int, hash_count: int) -> None:
        self.bit_count = bit_count
        self.hash_count = hash_count
        self.primary: Dict[bytes, Tuple[bytes, bytes]] = {}
        self.witnesses = _SparseMerkleMap()
        self.blocks = _SparseMerkleMap()

    def _positions(self, xtag: bytes) -> List[int]:
        digest = hashlib.sha256(b"\x15" + xtag).digest()
        a = int.from_bytes(digest[:16], "big")
        b = int.from_bytes(digest[16:], "big") or 1
        return [(a + i * b) % self.bit_count for i in range(self.hash_count)]

    @staticmethod
    def _block_key(block_index: int) -> bytes:
        return block_index.to_bytes(32, "big")

    def _get_block(self, block_index: int) -> bytes:
        return self.blocks.get(self._block_key(block_index)) or bytes(32)

    def _has(self, xtag: bytes) -> Tuple[bool, Optional[Tuple[int, SparseProof]]]:
        for pos in self._positions(xtag):
            block_index, bit = divmod(pos, 256)
            block = self._get_block(block_index)
            if not (block[bit // 8] & (1 << (bit % 8))):
                return False, (pos, self.blocks.proof(self._block_key(block_index)))
        return True, None

    def update(self, addr: bytes, encrypted_id: bytes, y_masked: bytes,
               xtag: bytes, wtag: bytes, witness_masked: bytes) -> tuple:
        if addr in self.primary or self.witnesses.get(wtag) is not None:
            raise ValueError("duplicate keyword-document pair or token collision")
        positions = self._positions(xtag)
        block_ids = sorted({p // 256 for p in positions})
        operations = []
        self.primary[addr] = (encrypted_id, y_masked)
        witness_proof = self.witnesses.proof(wtag)
        operations.append(("witness", wtag, witness_proof, witness_masked, self.witnesses.root))
        self.witnesses.set(wtag, witness_masked)
        changed: Dict[int, bytes] = {}
        for pos in positions:
            block_id, bit = divmod(pos, 256)
            block = bytearray(changed.get(block_id, self._get_block(block_id)))
            block[bit // 8] |= 1 << (bit % 8)
            changed[block_id] = bytes(block)
        for block_id, block in changed.items():
            key = self._block_key(block_id)
            proof = self.blocks.proof(key)
            operations.append(("bf", key, proof, block, self.blocks.root))
            self.blocks.set(self._block_key(block_id), block)
        return self.blocks.root, self.witnesses.root, operations

    def search(self, stag: Sequence[Tuple[bytes, bytes]],
               xtokens: Sequence[Sequence[bytes]]) -> Tuple[list, list, list]:
        candidates, results, proofs = [], [], []
        for index, (addr, y_mask) in enumerate(stag):
            entry = self.primary.get(addr)
            if entry is None:
                raise ValueError("server index is missing a primary entry")
            encrypted_id, y_masked = entry
            y = _xor(y_masked, y_mask)
            candidates.append(encrypted_id)
            aggregate = ZERO32
            failed: Optional[Tuple[int, list]] = None
            for secondary_index, epochs in enumerate(xtokens):
                epoch_proofs = []
                matched = False
                for epoch_key in epochs:
                    xtag = _hash(0x11, epoch_key, y)
                    present, absent_bf = self._has(xtag)
                    wtag = _hash(0x12, epoch_key, y)
                    if present:
                        masked = self.witnesses.get(wtag)
                        if masked is not None:
                            sigma = _xor(masked, _hash(0x13, epoch_key, y))
                            aggregate = _xor(aggregate, sigma)
                            matched = True
                            break
                        epoch_proofs.append(("witness-absent", wtag, self.witnesses.proof(wtag)))
                    else:
                        assert absent_bf is not None
                        epoch_proofs.append(("bf-zero", absent_bf[0], absent_bf[1]))
                if not matched:
                    failed = (secondary_index, epoch_proofs)
                    break
            if failed is None:
                results.append((index, encrypted_id))
                proofs.append(("match", index, aggregate))
            else:
                proofs.append(("non-match", index, failed[0], failed[1]))
        return candidates, results, proofs


def setup(capacity: int = 100_000, fp_rate: float = 1e-4) -> Tuple[ClientState, Server]:
    if capacity <= 0 or not 0 < fp_rate < 1:
        raise ValueError("capacity must be positive and fp_rate must be in (0, 1)")
    m = max(1, math.ceil(-capacity * math.log(fp_rate) / math.log(2) ** 2))
    k = max(1, round((m / capacity) * math.log(2)))
    client = ClientState(secrets.token_bytes(32), secrets.token_bytes(32), capacity,
                         fp_rate, m, k, {}, _EMPTY[256], _EMPTY[256])
    return client, Server(m, k)


def update(client: ClientState, server: Server,
           keyword: Union[str, BytesLike], identifier: Union[str, BytesLike]) -> None:
    w, ind = _bytes(keyword, "keyword"), _identifier(identifier)
    previous = client.keywords.get(w)
    state = KeywordState() if previous is None else KeywordState(
        previous.count, previous.epoch, previous.queried, previous.digest)
    if state.queried:
        state.epoch += 1
        state.queried = False
    state.count += 1
    i = state.count
    counter = _u64(i)
    addr = _prf(client.key_s, 0x01, w, counter)
    encrypted_id = _xor(ind, _prf(client.key_s, 0x02, w, counter))
    y = _prf(client.key_s, 0x03, ind)
    y_masked = _xor(y, _prf(client.key_s, 0x04, w, counter))
    epoch_key = _prf(client.key_s, 0x05, w, _u64(state.epoch))
    sigma = _prf(client.key_s, 0x06, w, ind)
    xtag = _hash(0x11, epoch_key, y)
    wtag = _hash(0x12, epoch_key, y)
    witness_masked = _xor(sigma, _hash(0x13, epoch_key, y))
    digest = (state.digest + _mset(client.key_h, i, encrypted_id)) % P

    # Server mutates first and returns old-state proofs; client commits only if valid.
    new_bf_root, new_w_root, operations = server.update(
        addr, encrypted_id, y_masked, xtag, wtag, witness_masked)
    root_bf, root_w = client.root_bf, client.root_w
    for kind, key, proof, value, operation_old_root in operations:
        root = root_bf if kind == "bf" else root_w
        if operation_old_root != root or _sparse_root(key, proof.value, proof) != root:
            raise ValueError("server returned an invalid update authentication path")
        derived = _sparse_root(key, value, proof)
        if kind == "bf":
            root_bf = derived
        else:
            root_w = derived
    if root_bf != new_bf_root or root_w != new_w_root:
        raise ValueError("invalid update response")
    state.digest = digest
    client.keywords[w] = state
    client.root_bf, client.root_w = new_bf_root, new_w_root


def search(client: ClientState, server: Server,
           keywords: Sequence[Union[str, BytesLike]]) -> Tuple[list, list, list]:
    query = [_bytes(w, "keyword") for w in keywords]
    if not query:
        raise ValueError("query must contain at least one keyword")
    if len(set(query)) != len(query):
        raise ValueError("query keywords must be distinct")
    if any(w not in client.keywords for w in query):
        return [], [], []
    query.sort(key=lambda w: client.keywords[w].count)
    primary = query[0]
    primary_state = client.keywords[primary]
    for w in query:
        client.keywords[w].queried = True
    stag = []
    for i in range(primary_state.count + 1):
        stag.append((_prf(client.key_s, 0x01, primary, _u64(i)),
                     _prf(client.key_s, 0x04, primary, _u64(i))))
    xtokens = [[_prf(client.key_s, 0x05, w, _u64(epoch))
                for epoch in range(client.keywords[w].epoch + 1)] for w in query[1:]]
    return server.search(stag, xtokens)


def verify(client: ClientState, keywords: Sequence[Union[str, BytesLike]],
           response: Tuple[Sequence[bytes], Sequence[Tuple[int, bytes]], Sequence[tuple]]) -> Union[set, str]:
    """Return verified canonical identifier bytes, or the literal string 'Reject'."""
    try:
        query = [_bytes(w, "keyword") for w in keywords]
        if not query or len(set(query)) != len(query):
            return "Reject"
        if any(w not in client.keywords for w in query):
            return set()
        query.sort(key=lambda w: client.keywords[w].count)
        primary = query[0]
        state = client.keywords[primary]
        candidates, results, proofs = response
        expected_n = state.count + 1
        if len(candidates) != expected_n or len(proofs) != expected_n:
            return "Reject"
        digest = sum(_mset(client.key_h, i, e) for i, e in enumerate(candidates)) % P
        if digest != state.digest:
            return "Reject"
        result_check, output = [], set()
        result_map = {r[0]: r for r in results}
        if len(result_map) != len(results):
            return "Reject"
        for i, (encrypted_id, proof) in enumerate(zip(candidates, proofs)):
            ind = _xor(encrypted_id, _prf(client.key_s, 0x02, primary, _u64(i)))
            if proof[0] == "match" and len(proof) == 3 and proof[1] == i:
                expected = ZERO32
                for w in query[1:]:
                    expected = _xor(expected, _prf(client.key_s, 0x06, w, ind))
                if not hmac.compare_digest(proof[2], expected):
                    return "Reject"
                result_check.append((i, encrypted_id))
                output.add(ind)
            elif proof[0] == "non-match" and len(proof) == 4 and proof[1] == i:
                secondary_index, epoch_proofs = proof[2], proof[3]
                if not 0 <= secondary_index < len(query) - 1:
                    return "Reject"
                w = query[secondary_index + 1]
                if len(epoch_proofs) != client.keywords[w].epoch + 1:
                    return "Reject"
                y = _prf(client.key_s, 0x03, ind)
                for epoch, item in enumerate(epoch_proofs):
                    key = _prf(client.key_s, 0x05, w, _u64(epoch))
                    if item[0] == "bf-zero" and len(item) == 3:
                        pos, merkle_proof = item[1], item[2]
                        xtag = _hash(0x11, key, y)
                        digest_bf = hashlib.sha256(b"\x15" + xtag).digest()
                        a, b = int.from_bytes(digest_bf[:16], "big"), int.from_bytes(digest_bf[16:], "big") or 1
                        valid_positions = [(a + j * b) % client.m for j in range(client.k)]
                        if pos not in valid_positions:
                            return "Reject"
                        block_id, bit = divmod(pos, 256)
                        block = bytearray(32)
                        # Proof format needs the authenticated block value; fetch proof has value attached below.
                        block_value = merkle_proof.value or bytes(32)
                        if block_value[bit // 8] & (1 << (bit % 8)):
                            return "Reject"
                        if _sparse_root(block_id.to_bytes(32, "big"), merkle_proof.value, merkle_proof) != client.root_bf:
                            return "Reject"
                    elif item[0] == "witness-absent" and len(item) == 3:
                        wtag, merkle_proof = item[1], item[2]
                        if wtag != _hash(0x12, key, y) or _sparse_root(wtag, None, merkle_proof) != client.root_w:
                            return "Reject"
                    else:
                        return "Reject"
            else:
                return "Reject"
        if results != result_check:
            return "Reject"
        return output
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        return "Reject"


if __name__ == "__main__":
    client, cloud = setup(capacity=10_000, fp_rate=1e-4)
    documents = {
        "alice": ["doc-1", "doc-2"],
        "secure": ["doc-1"],
        "searchable": ["doc-2"],
    }
    for word, ids in documents.items():
        for doc_id in ids:
            update(client, cloud, word, doc_id)
    response = search(client, cloud, ["alice", "secure"])
    verified = verify(client, ["alice", "secure"], response)
    print("Verified identifiers:", verified)
