"""Source rig UV borders at the base of the left palm."""

# The closed ring at the heel of the palm is slightly above the forearm join.
WRIST_CHART_RING = (54, 57, 60, 62, 64, 66, 68, 39, 36, 40, 42, 44, 46, 48, 50, 52)
WRIST_CHART_CONNECTOR = (54, 55)
THUMB_PAD_CUT = (62, 1031, 1034, 1035, 1018, 1019, 1009)
# The side seen head-on in the hold pose continues from the pad up the
# thumb and over its tip. End behind the tip so the blend falls away there.
THUMB_RADIAL_CUT = THUMB_PAD_CUT + (983, 984, 1664, 956, 955, 1635, 922, 921,
                                    1619, 1651, 896, 893, 1601, 1863, 859)
