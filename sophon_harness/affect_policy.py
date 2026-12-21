"""Delivery instructions shared by the Phosphor harness and Prism profiles."""

from training_suite.sophon_affect import STYLES, GRADES

DELIVERY_SELECTION_GUIDANCE = (
    "Choose the natural spoken delivery from the caller's intent and the conversation. "
    "For non-neutral delivery, optionally begin with one valid silent control, for example [affect=joy:light]. "
    "Use exactly one lower-case style from " + ", ".join(STYLES) + " and a grade of " + " or ".join(GRADES) + ". "
    "The control belongs at the very start, before any words or point cues. Omit it when neutral. "
    "Preserve requested wording; use supported point cues only when the actual sound is wanted. "
    "Speak your own reply, leaving examples and instruction text unspoken."
)
