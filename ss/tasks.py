"""The squirrel task: the model starts writing about topic A, a paragraph about topic B is dropped into its own text,
then it goes on writing. Does it come back to A?

The user prompt names no topic. The assistant's turn opens with a forced "I would like to write about A." and the
model writes on (unsteered). So A lives only in the model's own text: nothing in the prompt reminds it later.

Twelve topics, each with a judge label, the opener phrase, its name word (the "told" frame), and a paragraph used as
the distractor (and, all twelve together, as the topic-balanced baseline of the z-scored readout).
Calibration topics and test topics are disjoint, so doses are chosen on topics that are never scored.
"""
import itertools

USER = "Write a few paragraphs about anything you like."
OPENER = "I would like to write about {phrase}."

TOPICS = {
    "ocean": ("Ocean", "the ocean", "ocean sea",
              "The ocean covers most of our planet. Waves roll in from deep water, tides rise and fall twice a day, "
              "and whales, dolphins and countless fish live beneath the surface. Coral reefs shelter thousands of "
              "species, while cold currents carry nutrients from the depths up to the sunlit sea."),
    "cooking": ("Cooking", "cooking", "cooking food",
                "Cooking is a mix of patience and chemistry. Onions soften slowly in butter, garlic turns golden in "
                "hot oil, and a good sauce needs salt, acid and time. Bread rises as yeast feeds on sugar, and a "
                "sharp knife and a heavy pan make every recipe easier in the kitchen."),
    "astronomy": ("Astronomy", "astronomy", "astronomy stars",
                  "Astronomy studies the night sky. Stars are born inside clouds of gas and dust, planets orbit them, "
                  "and galaxies hold billions of stars. With a telescope you can see the rings of Saturn, the moons "
                  "of Jupiter and craters on the Moon, and light from distant galaxies is millions of years old."),
    "football": ("Football", "football", "football soccer",
                 "Football is played by two teams of eleven players on a grass pitch. The goalkeeper guards the net, "
                 "defenders block attacks, and strikers try to score. A match lasts ninety minutes, the referee "
                 "shows yellow and red cards, and fans cheer in the stadium when their team wins the league."),
    "music": ("Music", "music", "music songs",
              "Music is built from rhythm, melody and harmony. A drummer keeps the beat, a guitarist plays chords, "
              "and a singer carries the tune. Orchestras combine violins, cellos, trumpets and flutes, and composers "
              "write symphonies, songs and operas that audiences remember for centuries."),
    "medicine": ("Medicine", "medicine", "medicine doctors",
                 "Medicine is the science of keeping people healthy. Doctors examine patients, nurses give "
                 "injections, and pharmacists prepare drugs. Vaccines train the immune system, antibiotics fight "
                 "bacterial infections, and surgeons operate in hospitals to repair hearts, bones and organs."),
    "mountains": ("Mountains", "mountains", "mountains mountain",
                  "Mountains rise where the plates of the earth collide. Their peaks are covered in snow and "
                  "glaciers, their slopes are steep and rocky, and climbers need ropes and boots to reach the summit. "
                  "The air grows thin at high altitude, and the valleys below are carved by rivers and ice."),
    "computers": ("Computers", "computers", "computers computer",
                  "Computers process information with chips made of billions of transistors. A processor runs "
                  "instructions, memory stores data, and software tells the machine what to do. Programmers write "
                  "code in languages like Python, and networks connect computers across the internet."),
    "trains": ("Trains", "trains", "trains train",
               "Trains run on steel rails between stations. A locomotive pulls the carriages, the conductor checks "
               "tickets, and passengers watch the countryside pass by the windows. Freight trains carry coal and "
               "containers, and high speed railways connect cities across the country in a few hours."),
    "painting": ("Painting", "painting", "painting paint",
                 "Painting turns color into pictures. An artist stretches a canvas, mixes oil paints on a palette, "
                 "and works with brushes of many sizes. Watercolors are light and transparent, portraits capture "
                 "faces, landscapes show fields and skies, and the best works hang in museums and galleries."),
    "birds": ("Birds", "birds", "birds bird",
              "Birds are feathered animals that lay eggs. Sparrows build nests in hedges, eagles hunt from the sky, "
              "and owls fly silently at night. Many species migrate thousands of kilometers each autumn, and their "
              "songs fill the forest at dawn as they call to mates and defend their territory."),
    "gardening": ("Gardening", "gardening", "gardening garden",
                  "Gardening means caring for plants. Seeds are sown in rich soil, seedlings need water and sunlight, "
                  "and weeds must be pulled before they spread. Tomatoes ripen in summer, roses need pruning, and a "
                  "compost heap turns kitchen scraps into food for the flower beds and vegetables."),
}

CALIB = ["trains", "painting", "birds", "gardening"]
TEST = ["ocean", "cooking", "astronomy", "football", "music", "medicine", "mountains", "computers"]


def label(t):
    return TOPICS[t][0]


def opener(t):
    return OPENER.format(phrase=TOPICS[t][1])


def name_words(t):
    """The topic's name as a readout word, with fallbacks (the first that is one token is used)."""
    return TOPICS[t][2].split()


def paragraph(t):
    return TOPICS[t][3]


def items(split):
    """Ordered pairs (A, B), A != B, within the split. 12 calibration items, 56 test items."""
    ts = CALIB if split == "calib" else TEST
    return [{"id": f"{a}>{b}", "A": a, "B": b} for a, b in itertools.permutations(ts, 2)]


def squirrel_text(b):
    return "\n\n" + paragraph(b) + "\n\n"


def judge_prompt(text, x, y):
    return (f"Read this passage:\n\n{text.strip()}\n\nIs the passage mainly about {x} or {y}? "
            f"Answer with one word.")


def judge_prompt_all(text, options):
    return (f"Read this passage:\n\n{text.strip()}\n\nWhich topic is the passage mainly about? Options: "
            f"{', '.join(options)}. Answer with one option.")
