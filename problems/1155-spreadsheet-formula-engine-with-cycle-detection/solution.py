import re


def evaluate(operations):
    cells = {}
    results = []
    token_pattern = re.compile(r"[A-Z]+\d+|\d+|[+\-*]")

    def resolve(cell, visiting, memo):
        if cell in visiting:
            return "CYCLE"
        if cell in memo:
            return memo[cell]
        if cell not in cells:
            return 0

        raw = cells[cell].strip()
        if not raw.startswith("="):
            val = int(raw)
            memo[cell] = val
            return val

        visiting.add(cell)
        tokens = token_pattern.findall(raw[1:])

        # Helper to turn a token (cell name or integer literal) into an int
        def eval_operand(tok):
            if tok[0].isdigit():
                return int(tok)
            return resolve(tok, visiting, memo)

        # Evaluate first operand
        first_val = eval_operand(tokens[0])
        if first_val == "CYCLE":
            visiting.remove(cell)
            return "CYCLE"

        # Pass 1: Resolve multiplication (*) left-to-right
        reduced_tokens = [first_val]
        i = 1
        while i < len(tokens):
            op = tokens[i]
            next_val = eval_operand(tokens[i + 1])
            if next_val == "CYCLE":
                visiting.remove(cell)
                return "CYCLE"

            if op == "*":
                reduced_tokens[-1] *= next_val
            else:
                reduced_tokens.append(op)
                reduced_tokens.append(next_val)
            i += 2

        # Pass 2: Resolve addition (+) and subtraction (-) left-to-right
        total = reduced_tokens[0]
        i = 1
        while i < len(reduced_tokens):
            op = reduced_tokens[i]
            val = reduced_tokens[i + 1]
            if op == "+":
                total += val
            else:
                total -= val
            i += 2

        visiting.remove(cell)
        memo[cell] = total
        return total

    for op in operations:
        action = op[0]
        if action == "set":
            _, cell, value = op
            cells[cell] = value
        elif action == "get":
            _, cell = op
            results.append(resolve(cell, set(), {}))

    return results