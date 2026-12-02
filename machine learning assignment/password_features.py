import string

FEATURE_NAMES = [
    "length",
    "upper_count",
    "lower_count",
    "digit_count",
    "special_count",
    "other_count",
    "upper_ratio",
    "lower_ratio",
    "digit_ratio",
    "special_ratio",
    "other_ratio",
    "unique_chars",
    "unique_ratio",
    "max_repeat",
    "class_transitions",
    "has_upper",
    "has_lower",
    "has_digit",
    "has_special",
    "unique_specials",
    "unique_digits",
]

SPECIAL_CHARS = frozenset(string.punctuation)


def _kind(char):
    if char.isupper():
        return "u"
    if char.islower():
        return "l"
    if char.isdigit():
        return "d"
    if char in SPECIAL_CHARS:
        return "s"
    return "o"


def extract_features(password):
    upper = lower = digit = special = other = 0
    transitions = 0
    max_repeat = 0
    previous_kind = None
    previous_char = None
    repeat = 0
    unique = set()
    unique_specials = set()
    unique_digits = set()

    for char in password:
        unique.add(char)
        kind = _kind(char)
        if kind == "u":
            upper += 1
        elif kind == "l":
            lower += 1
        elif kind == "d":
            digit += 1
            unique_digits.add(char)
        elif kind == "s":
            special += 1
            unique_specials.add(char)
        else:
            other += 1

        if kind != previous_kind:
            if previous_kind is not None:
                transitions += 1
            previous_kind = kind

        if char == previous_char:
            repeat += 1
        else:
            repeat = 1
            previous_char = char
        if repeat > max_repeat:
            max_repeat = repeat

    length = len(password)
    inverse = 1.0 / length if length else 0.0
    return (
        length,
        upper,
        lower,
        digit,
        special,
        other,
        upper * inverse,
        lower * inverse,
        digit * inverse,
        special * inverse,
        other * inverse,
        len(unique),
        len(unique) * inverse,
        max_repeat,
        transitions,
        int(upper > 0),
        int(lower > 0),
        int(digit > 0),
        int(special > 0),
        len(unique_specials),
        len(unique_digits),
    )
