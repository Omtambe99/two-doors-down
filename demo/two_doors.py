"""The trap in this dataset, in one file you can run.

    python demo/two_doors.py

We can't share the competition data, so this script invents a small town with the same two habits:

  * about half of the records that belong to nobody copy a real business and move it a few doors down
  * those copies are clean, while a business's own records are the damaged ones

Then it matches records to businesses in three ways and scores each with the competition's formula.

Written for this repository. It is not part of our submission, and the scores only describe the toy town.
Needs Python 3.9 or newer and nothing else.
"""
import random

FIRST = ("Kaveri Mandovi Falcon Orchid Sunrise Lotus Harbour Cedar Monsoon Banyan Comet Jasmine Pioneer Granite Saffron "
         "Meridian Copper Juniper Skylark Riverside Amber Willow Paragon Crescent Maple Anchor Summit Velvet Indigo "
         "Tamarind Magpie Quartz Heron Almond Beacon Cobalt Thistle Marigold Peacock Lantern").split()
TRADE = ("Traders Bakery Motors Pharmacy Stationers Electricals Tailors Opticals Hardware Sweets Furniture Printers "
         "Textiles Jewellers Plumbing Florists Books Dairy Ceramics Travels").split()
STREET = "Mill Station Temple Lake Market Garden College Canal".split()
DOORS_DOWN = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]      # the offsets we found in the real data


# ---- the town ----------------------------------------------------------------------------------------------------

def typo(rng, word):
    i = rng.randrange(1, len(word) - 1)
    return rng.choice([word[:i] + word[i + 1:],                              # drop a letter
                       word[:i] + word[i + 1] + word[i] + word[i + 2:]])     # swap two


def damaged(rng, name, number, street):
    """One of the business's own records, the way they arrive: rarely clean."""
    first, trade = name.split()
    if rng.random() < 0.08:
        return f"{first}{trade}.com".lower(), None, ""
    if rng.random() < 0.45:
        trade = typo(rng, trade)
    if rng.random() < 0.25:
        first = typo(rng, first)
    name = f"{first} {trade}" + rng.choice(["", "", " Pvt Ltd", " & Co"])
    if rng.random() < 0.15:
        return name, None, ""                                                # no address at all
    if rng.random() < 0.12:
        number = None
    return name, number, f"{street} {rng.choice(['Road', 'Rd'])}"


def make_town(seed, size=400):
    """Returns the businesses, the records, who owns each record, and which records are copies of which business."""
    rng = random.Random(seed)
    businesses = []
    while len(businesses) < size:
        b = (f"{rng.choice(FIRST)} {rng.choice(TRADE)}", rng.randint(1, 150), rng.choice(STREET))
        businesses.append(b)
        if rng.random() < 0.10:                                              # a real rival down the road
            businesses.append((f"{b[0].split()[0]} {rng.choice(TRADE)}", b[1] + rng.choice(DOORS_DOWN), b[2]))
    records, owner, copies = [], [], []
    for i, b in enumerate(businesses):
        for _ in range(rng.choices(range(9), [6, 13, 17, 18, 16, 12, 9, 6, 3])[0]):
            records.append(damaged(rng, *b))
            owner.append(i)
    for _ in range(int(len(records) * 0.35)):                                # 26% of all records belong to nobody
        i = rng.randrange(len(businesses))
        name, number, street = businesses[i]
        kind = rng.random()
        if kind < 0.52:
            copies.append((i, len(records)))
        if kind < 0.21:                                                      # same name, a few doors down
            number += rng.choice(DOORS_DOWN)
        elif kind < 0.52:                                                    # one extra word, a few doors down
            name += " " + rng.choice(["Group", "Partners", "Holdings"])
            number += rng.choice(DOORS_DOWN)
        else:                                                                # somebody else entirely
            name, number = f"{rng.choice(FIRST)} {rng.choice(TRADE)}", rng.randint(1, 150)
        records.append((name, number, f"{street} Road"))
        owner.append(None)
    return businesses, records, owner, copies


# ---- three ways to match -----------------------------------------------------------------------------------------

def trigrams(text):
    text = f"  {text.lower()} "
    return {text[i:i + 3] for i in range(len(text) - 2)}


def alike(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def similarities(businesses, records):
    """How alike each pair looks, 0 to 1, on name and address together. Hopeless pairs are skipped."""
    left = [(trigrams(n), trigrams(f"{num} {st} Road")) for n, num, st in businesses]
    right = [(trigrams(n), trigrams(f"{num or ''} {st}") if st else None) for n, num, st in records]
    out = {}
    for r, (r_name, r_addr) in enumerate(right):
        for b, (b_name, b_addr) in enumerate(left):
            name = alike(b_name, r_name)
            if name > 0.3:
                out[b, r] = name if r_addr is None else (name + alike(b_addr, r_addr)) / 2
    return out


def by_looks(sims, businesses, records):
    return sims


def check_number(sims, businesses, records):
    """A different house number is a different shop, however alike the rest looks."""
    return {(b, r): s for (b, r), s in sims.items() if records[r][1] in (None, businesses[b][1])}


def ask_rivals(sims, businesses, records):
    """A record has one owner. If another business fits it better, let it go."""
    sims = check_number(sims, businesses, records)
    best = {}
    for (b, r), s in sims.items():
        best[r] = max(s, best.get(r, 0))
    return {(b, r): s for (b, r), s in sims.items() if s == best[r]}


# ---- the score ---------------------------------------------------------------------------------------------------

def f05(pairs, owner, size):
    """The competition's score: F0.5 for each business, then the plain average.
    With t true records, p predicted and k right, F0.5 = 5k / (t + 4p). No records and no guesses scores 1."""
    true, guessed, right = [0] * size, [0] * size, [0] * size
    for o in owner:
        if o is not None:
            true[o] += 1
    for b, r in pairs:
        guessed[b] += 1
        right[b] += owner[r] == b
    return sum(1.0 if t == p == 0 else 5 * k / (t + 4 * p) for t, p, k in zip(true, guessed, right)) / size


def main():
    practice, test = make_town(1), make_town(2)
    sims = [similarities(town[0], town[1]) for town in (practice, test)]

    businesses, records, owner, copies = test
    mine = [sims[1].get((b, r), 0) for r, b in enumerate(owner) if b is not None]
    theirs = [sims[1].get(pair, 0) for pair in copies]
    print(f"A made-up town: {len(businesses)} businesses, {len(records)} records, {owner.count(None)} of them nobody's.\n")
    print("How alike do they look, from 0 to 1?")
    print(f"  {sum(mine) / len(mine):.2f}  a business and its own records")
    print(f"  {sum(theirs) / len(theirs):.2f}  a business and a copy a few doors down\n")

    print("   F0.5  wrong  missed")
    for label, rule in [("match whatever looks alike", by_looks),
                        ("... unless the house numbers disagree", check_number),
                        ("... and nobody else fits the record better", ask_rivals)]:
        kept = [rule(s, town[0], town[1]) for s, town in zip(sims, (practice, test))]

        def score(cut, town, k):
            return f05([p for p, s in k.items() if s >= cut], town[2], len(town[0]))

        cut = max((c / 100 for c in range(30, 100, 2)), key=lambda c: score(c, practice, kept[0]))   # tuned on one town
        pairs = [p for p, s in kept[1].items() if s >= cut]                                          # scored on another
        hit = sum(owner[r] == b for b, r in pairs)
        print(f"  {score(cut, test, kept[1]):.3f}  {len(pairs) - hit:5}  {len(records) - owner.count(None) - hit:6}  {label}")


if __name__ == "__main__":
    main()
