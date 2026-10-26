"""Handcrafted graphs with known answers. Account ids look like '1-FIH'; txn ids are unique strings.

Times are given in hours after T0 (2022-09-01 00:00 UTC). Default window is 96 hours.
"""
T0 = 1661990400
H = 3600


class Toy:
    def __init__(self):
        self.edges = []
        self._n = 0
        self.ids = {}  # label -> txn_id

    def edge(self, src, dst, hours, label=None, amount=100.0):
        self._n += 1
        tid = f"T{self._n:05d}"
        self.edges.append({"s": f"1-{src}", "d": f"1-{dst}", "id": tid, "ts": int(T0 + hours * H), "amt": amount})
        if label:
            self.ids[label] = tid
        return tid


def build() -> Toy:
    g = Toy()
    # fan-in: 5 distinct senders inside 96h -> match. Decoys: spread out, one sender repeated, 4 senders + self loops.
    for i, h in enumerate([0, 10, 20, 30, 40], 1): g.edge(f"FIS{i}", "FIH", h, f"fi{i}")
    for i, h in enumerate([0, 100, 200, 300, 400], 1): g.edge(f"FDS{i}", "FID1", h)
    for h in range(0, 60, 10): g.edge("FIX", "FID2", h)
    for i in range(1, 5): g.edge(f"FYS{i}", "FID3", i)
    for h in range(3): g.edge("FID3", "FID3", h)
    # fan-out mirror
    for i, h in enumerate([0, 10, 20, 30, 40], 1): g.edge("FOH", f"FOR{i}", h, f"fo{i}")
    for i in range(1, 5): g.edge("FOD", f"FOQ{i}", i)
    # cycles
    g.edge("CA", "CB", 0, "c2a"); g.edge("CB", "CA", 5, "c2b")
    g.edge("DA", "DB", 0, "c3a"); g.edge("DB", "DC", 10, "c3b"); g.edge("DC", "DA", 20, "c3c")
    g.edge("EA", "EB", 20); g.edge("EB", "EC", 10); g.edge("EC", "EA", 0)           # wrong time order
    g.edge("FA", "FB", 0); g.edge("FB", "FC", 100); g.edge("FC", "FA", 200)          # too slow
    for i in range(6): g.edge(f"S{i}", f"S{(i + 1) % 6}", i, f"c6_{i}")              # 6-cycle
    for i in range(7): g.edge(f"Z{i}", f"Z{(i + 1) % 7}", i)                         # 7-cycle: out of scope
    g.edge("GA", "GB", 0, "cw1"); g.edge("GB", "GC", 48, "cw2"); g.edge("GC", "GA", 96, "cw3")  # span exactly 96h
    # a cycle whose earliest hop is not at the node we anchor on
    g.edge("MA", "MB", 30, "cr1"); g.edge("MB", "MC", 40, "cr2"); g.edge("MC", "MA", 10, "cr0")  # MC->MA earliest
    # scatter-gather: 4 intermediates, each paid then forwards
    for i in range(1, 5):
        g.edge("SGA", f"SGB{i}", i - 1, f"sg_in{i}"); g.edge(f"SGB{i}", "SGC", 10 + i, f"sg_out{i}")
    for i in range(1, 5):  # wrong order: forwards before being paid
        g.edge("SDA", f"SDB{i}", 20 + i); g.edge(f"SDB{i}", "SDC", 10 + i)
    for i in range(1, 5):  # 3 of 4 ordered
        g.edge("SEA", f"SEB{i}", i); g.edge(f"SEB{i}", "SEC", i + 5 if i < 4 else i - 1)
    # scatter-gather where one intermediate forwards twice: its first transfer pairs with two onward transfers
    for i in range(1, 4):
        g.edge('SHA', f'SHB{i}', i - 1, f'sh_in{i}'); g.edge(f'SHB{i}', 'SHC', 10 + i, f'sh_out{i}')
    g.edge('SHB1', 'SHC', 20, 'sh_out1b')
    # gather-scatter: gather first, then scatter
    for i in range(1, 5): g.edge(f"GSS{i}", "GSH", i - 1, f"gs_in{i}")
    for i in range(1, 5): g.edge("GSH", f"GSD{i}", 9 + i, f"gs_out{i}")
    for i in range(1, 5): g.edge("GXH", f"GXD{i}", i - 1)                           # scatter first
    for i in range(1, 5): g.edge(f"GXS{i}", "GXH", 9 + i)
    # hub bigger than the per-hub cap
    for i in range(12): g.edge(f"BIG{i}", "BIGH", i)
    return g
