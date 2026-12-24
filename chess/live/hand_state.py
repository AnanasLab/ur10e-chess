"""Interpret a stopped Robotiq after manual release in the upright chess set."""

# Largest horizontal extent in the set is the 36 mm king/queen base.
MAX_UPRIGHT_WIDTH = .036


def manually_open(g, gap):
    # GTO=0 leaves OBJ without a completed motion code. Only accept an
    # unloaded opening wider than any upright piece, with the target reached.
    return (g["GTO"] == 0 and g["OBJ"] in (0, 3) and g["COU"] == 0
            and abs(g["PRE"] - g["POS"]) <= 5 and gap > MAX_UPRIGHT_WIDTH)
