def is_nested(string):
    stack = []
    found_nested = False

    for char in string:
        if char == '[':
            stack.append(char)
        elif char == ']' and stack:
            stack.pop()
            if found_nested:
                return True
            if stack:
                found_nested = True

    return False
