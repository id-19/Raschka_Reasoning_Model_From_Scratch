"""Words and sentence templates for the capital-letter and pronoun measures.

The unseen names were checked against data/tinystories_words.json: none occurs in the local TinyStories copy, in
any capitalisation (test_dynamics.py checks this again). The seen ones occur often, and as lower-case words only rarely.
"""
UNSEEN_PERSON = """Kabir Aditi Ananya Vikram Aarav Ishaan Deepak Kavya Farida Hassan Wei Hiroshi Kenji Dmitri Giovanni
Thabo Nikolai Svetlana Rajesh Pooja Santiago Rishi Imran Bilal Mikhail Beatriz Bjorn Takumi Haruto""".split()
UNSEEN_PLACE = """Delhi Mumbai Kolkata Chennai Jaipur Bangalore Lagos Moscow Lisbon Vienna Prague Oslo Helsinki Dublin Istanbul
Bangkok Hanoi Seoul Bogota Havana Toronto Melbourne Norway Dhaka Karachi Kyoto Osaka Warsaw Athens Naples""".split()
SEEN_PERSON = "Tom Ben Anna Mia Sam Timmy Amy Lucy Tim Sara Max Jane Joe Kate Emma".split()
SEEN_PLACE = "Africa America Australia Canada France India Egypt Paris".split()
COMMON_NOUN = "dog cat ball tree girl boy bird house car flower book hat toy cake fish".split()  # the right spelling is lower case

# {x} is the word. "cued" templates make it clear that a name comes next; "plain" ones only put it where a name could be.
PERSON_TEMPLATES = {
    "cued": ["She had a new friend. Her name was {x}.", "One day, Tom met a boy named {x}.",
             "The little dog's name was {x}.", "Mom smiled and said, my name is {x}."],
    "plain": ["Mom gave a big hug to {x}.", "{x} was very happy.", "One day, they saw {x} at the park."],
}
PLACE_TEMPLATES = {
    "cued": ["They went to a big city called {x}.", "The family lived in a town called {x}.",
             "She wanted to visit a faraway place named {x}."],
    "plain": ["They flew to {x} last week.", "Dad was born in {x}.", "She saw {x} on the map."],
}
NOUN_TEMPLATES = {"cued": [], "plain": ["She saw a {x} at the park.", "The {x} was very happy.", "Mom gave a big hug to the {x}."]}

GROUPS = {  # group -> (words, templates)
    "unseen_person": (UNSEEN_PERSON, PERSON_TEMPLATES), "unseen_place": (UNSEEN_PLACE, PLACE_TEMPLATES),
    "seen_person": (SEEN_PERSON, PERSON_TEMPLATES), "seen_place": (SEEN_PLACE, PLACE_TEMPLATES),
    "common_noun": (COMMON_NOUN, NOUN_TEMPLATES),
}

GIRLS, BOYS = "Lily Mia Anna Amy Lucy Sara".split(), "Tom Ben Max Sam Tim Jack".split()
INTROS = ["{x} went to the park.", "{x} had a red ball.", "{x} lived in a small house."]
FILLERS = ["The sun was bright.", "The birds sang in the trees.", "It was a warm day.", "The wind was soft."]  # no pronouns
MAX_DISTANCE = 3
