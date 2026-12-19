"""Render the fixed English panel without trial metadata, identities, scores or outcomes."""
import hashlib
import itertools
import json
from pathlib import Path
import re

DEST = Path(__file__).resolve().parents[1] / "tables" / "held_language.json"

# Each tuple consists of three independent wordings for a one-stage decision.
SINGLE = {
    (0, 0): (
        "Correct the grasp and retry the object you tried first.",
        "Leave the two later attempts alone. Take another run at the earliest one.",
        "Which object should get another try? Go back to the one you attempted before either of the others.",
    ),
    (0, 1): (
        "Retry the object whose attempt came in the middle of the sequence.",
        "Leave the earliest and latest attempts alone. Correct the grasp on the object you tried in between.",
        "For the next grasp, choose the object you tried after one of the others but before the other.",
    ),
    (0, 2): (
        "Correct the grasp on the object you attempted last and try again.",
        "Leave the two earlier attempts alone. Retry the most recent one.",
        "Which object should get another try? Pick the one you attempted after both of the others.",
    ),
    (1, 0): (
        "Retry the object with the smallest absolute alignment error along the y-axis.",
        "Leave the two larger y-axis misalignments alone. Retry the grasp whose y-axis error was closest to zero.",
        "Choose the best aligned object for another grasp, judging only by the magnitude of the y-axis offset.",
    ),
    (1, 1): (
        "Retry the object with the middle value of absolute y-axis alignment error.",
        "Ignore the smallest and largest y-axis offsets in magnitude. Retry the grasp with the offset in between.",
        "For the next attempt, choose the object whose y-axis misalignment was greater in magnitude than one of the others and smaller than the other.",
    ),
    (1, 2): (
        "Retry the object with the largest absolute alignment error along the y-axis.",
        "Leave the two smaller y-axis misalignments alone. Retry the grasp whose y-axis error was farthest from zero.",
        "Choose the worst aligned object for another grasp, judging only by the magnitude of the y-axis offset.",
    ),
    (2, 0): (
        "Retry the object whose rim the gripper came closest to during approach.",
        "Leave the two larger minimum clearances alone. Retry the object with the smallest gripper-to-rim gap recorded on approach.",
        "Choose a grasp to retry by comparing the gripper's closest approach to each rim. Take the shortest of those distances.",
    ),
    (2, 1): (
        "For each approach, consider the smallest gap between the gripper and the rim. Retry the object with the middle value.",
        "Set aside the two extremes in minimum gripper-to-rim distance during approach. Give the object in between another try.",
        "Choose a grasp to retry by comparing how close the gripper came to each rim on approach. Take the median of those distances.",
    ),
    (2, 2): (
        "Retry the object with the largest minimum distance from the gripper to the rim during approach.",
        "Leave the two smaller minimum clearances alone. Retry the grasp that stayed farthest from the rim even at the gripper's closest point on approach.",
        "Choose a grasp to retry by comparing the gripper's closest approach to each rim. Take the longest of those distances.",
    ),
}

# All filters are superlatives over three attempts. All subsequent choices are
# comparatives restricted to the remaining pair, including the goal-first style.
FILTER = {
    (0, 0): ("the object you tried first", "the object from the earliest attempt", "the object you attempted before both others"),
    (0, 2): ("the object you tried last", "the object from the most recent attempt", "the object you attempted after both others"),
    (1, 0): ("the object with the smallest absolute y-axis alignment error", "the object whose y-axis alignment error was closest to zero", "the object with the least y-axis misalignment in magnitude"),
    (1, 2): ("the object with the largest absolute y-axis alignment error", "the object whose y-axis alignment error was farthest from zero", "the object with the greatest y-axis misalignment in magnitude"),
    (2, 0): ("the object whose rim the gripper came closest to during approach", "the object with the smallest minimum gripper-to-rim gap during approach", "the object with the shortest distance from the gripper to the rim at closest approach"),
    (2, 2): ("the object with the largest minimum gripper-to-rim gap during approach", "the object whose rim stayed farthest from the gripper even at closest approach", "the object with the longest distance from the gripper to the rim at closest approach"),
}
PICK = {
    (0, 0): ("the one you attempted earlier", "the one you tried before the other", "whichever object you tried earlier"),
    (0, 2): ("the one you attempted later", "the one you tried after the other", "whichever object you tried more recently"),
    (1, 0): ("the one with the smaller absolute y-axis alignment error", "the one whose y-axis alignment error was closer to zero", "whichever object had less y-axis misalignment in magnitude"),
    (1, 2): ("the one with the larger absolute y-axis alignment error", "the one whose y-axis alignment error was farther from zero", "whichever object had more y-axis misalignment in magnitude"),
    (2, 0): ("the one with the smaller minimum gripper-to-rim gap during approach", "the one whose rim the gripper came closer to during approach", "whichever object had the shorter gripper-to-rim distance at closest approach"),
    (2, 2): ("the one with the larger minimum gripper-to-rim gap during approach", "the one whose rim was farther from the gripper at closest approach", "whichever object had the longer gripper-to-rim distance at closest approach"),
}


def wording(rule, style):
    a, i, b, j = rule
    if a == -1:
        return SINGLE[b, j][style]
    omit, take = FILTER[a, i][style], PICK[b, j][style]
    return (
        f"Exclude {omit}. Of the remaining two, retry {take}.",
        f"Leave {omit} untouched. For the next grasp, choose {take} from the other two.",
        f"I want another attempt on {take}. Make that comparison only after ruling out {omit}.",
    )[style]


def render():
    rules = [(-1, -1, *pair) for pair in SINGLE]
    rules += [(*f, *p) for f in FILTER for p in PICK if f[0] != p[0]]
    return [dict(id=3*n+s, rule=list(rule), style=s, text=wording(rule,s))
            for n,rule in enumerate(sorted(rules)) for s in range(3)]


def check(rows):
    assert len(rows) == len({r['text'].lower() for r in rows}) == 99
    expected = {(-1, -1, a, i) for a in range(3) for i in range(3)}
    expected |= {(a,i,b,j) for a,b in itertools.permutations(range(3),2)
                 for i,j in itertools.product((0,2), repeat=2)}
    assert [(tuple(r['rule']), r['style']) for r in rows] == list(itertools.product(sorted(expected), range(3)))
    for n,r in enumerate(rows):
        assert r['id'] == n and r['text'].endswith('.')
        assert not re.search(r'\d|\b[A-C]\b|[{}\[\]]',r['text'])
        a,i,b,j = r['rule']
        text = r['text'].lower()
        # Cross-check each independent clause for axis vocabulary and polarity.
        def check_axis(t, axis):
            assert ('y-axis' in t) == (axis == 1)
            assert ('rim' in t and 'gripper' in t and 'approach' in t) == (axis == 2)
        if a == -1:
            check_axis(text,b)
        else:
            omit,take = text.split('. ') if r['style']<2 else text.split('. ')[::-1]
            check_axis(omit,a)
            check_axis(take,b)
            assert bool(re.search(r'first|earliest|before|smallest|closest to|least|shortest',omit)) == (i==0)
            assert bool(re.search(r'earlier|before|smaller|closer to|less |shorter',take)) == (j==0)
            assert bool(re.search(r'last|most recent|after both|largest|farthest|greatest|longest',omit)) == (i==2)
            assert bool(re.search(r'later|after the other|larger|farther|more |longer',take)) == (j==2)


if __name__ == '__main__':
    rows = render()
    check(rows)
    data = (json.dumps(rows, ensure_ascii=False, indent=2)+'\n').encode()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(data)
    print(len(rows),hashlib.sha256(data).hexdigest())
