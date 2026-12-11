def execution_mode(mode: str,
                   option: str):
    """
    Show execution mode status

    :param mode: execution mode
    :param option: execution option
    :return: show execution status
    """

    if option == 'start':
        print("Execution Mode: {}".format(mode.upper()))

    elif option == 'complete':
        print("\nExecution Mode: {} Complete".format(mode.upper()))

    else:
        raise ValueError(
            f"Invalid execution option '{option}'. Expected one of [start, complete]. "
            f"File: {__file__}"
        )
