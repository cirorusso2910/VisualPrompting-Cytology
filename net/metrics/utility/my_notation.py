def scientific_notation(number: float) -> str:
    """
    Transforms a real number with a scientific notation
    example: 0.0001 -> 1e-04

    :param number: real number
    :return: number in scientific notation
    """

    mantissa, exponent = ('%e' % number).split('e')

    return mantissa.rstrip('0').rstrip('.') + 'e' + exponent
