from enum import StrEnum

class ChunkerEnum(StrEnum):
    FIXED_SIZE = 'fixed'
    RECURSIVE_STRUCTURALLY_AWARE = 'recursive_structurally_aware'
    BY_SECTION = 'by_section'

class RetrieverEnum(StrEnum):
    DENSE = 'dense'
    SPARSE = 'sparse'
    HYBRID = 'hybrid'