"""Version- and platform-independent deterministic random stream.

``random.Random`` is not guaranteed to produce identical sequences for ``choice``/``shuffle``
across Python versions, so the generator uses SHA-256 in counter mode instead.

A stream is identified by a key tuple, e.g. ``Stream(master_seed, "passage", role, index, attempt)``.
Different keys give independent streams, so every generated item depends only on its own key
(never on generation order).
"""

from __future__ import annotations

import hashlib


class Stream:
    def __init__(self, *key) -> None:
        self._key = "\x1f".join(str(k) for k in key).encode("utf-8")
        self._ctr = 0
        self._buf = b""

    def _bytes(self, n: int) -> bytes:
        while len(self._buf) < n:
            block = hashlib.sha256(self._key + b"\x00" + str(self._ctr).encode("ascii")).digest()
            self._buf += block
            self._ctr += 1
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def randbelow(self, n: int) -> int:
        if n <= 0:
            raise ValueError("n must be positive")
        if n == 1:
            return 0
        nbytes = (n.bit_length() + 7) // 8 + 1
        limit = (256**nbytes // n) * n  # rejection sampling: unbiased
        while True:
            v = int.from_bytes(self._bytes(nbytes), "big")
            if v < limit:
                return v % n

    def randint(self, a: int, b: int) -> int:
        return a + self.randbelow(b - a + 1)

    def choice(self, seq):
        return seq[self.randbelow(len(seq))]

    def shuffle(self, items: list) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.randbelow(i + 1)
            items[i], items[j] = items[j], items[i]

    def sample(self, seq, k: int) -> list:
        pool = list(seq)
        if k > len(pool):
            raise ValueError("sample larger than population")
        out = []
        for _ in range(k):
            out.append(pool.pop(self.randbelow(len(pool))))
        return out

    def hex(self, n: int) -> str:
        return self._bytes((n + 1) // 2).hex()[:n]
