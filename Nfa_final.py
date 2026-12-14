"""NFA Prefix & Suffix Lab -- readable educational implementation.
Based on Yamamoto and Fujiwara (2021), DOI 10.1587/transinf.2020FCP0010.
Syntax: ASCII letters/digits, + or | (union), concatenation, *, parentheses.
Run: python nfa_readable.py          (GUI)
     python nfa_readable.py --test   (automated tests)
     python nfa_readable.py --demo   (console example)
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import math
import re
import sys

EPSILON = ""  # A transition that consumes no input.
EXAMPLE = "(a*b+a*ba+a*)*b"


@dataclass
class NFA:
    """The automaton: states, initial state, accepting states and transitions."""
    states: set
    start_state: int
    final_states: set
    transitions: set  # (source, symbol, destination)

    @property
    def alphabet(self):
        return {symbol for _, symbol, _ in self.transitions if symbol != EPSILON}


@dataclass
class Fragment:
    """A partial Thompson automaton, with one entrance and one exit."""
    start: int
    end: int
    expression: str
    states: set


# PART 1: THOMPSON CONSTRUCTION AND PREFIX/SUFFIX LABELS
class ThompsonBuilder:
    """Parse the regex and build fragments recursively: union, concat, star."""
    def __init__(self, pattern):
        self.pattern = pattern.replace('|', '+')
        self.position = 0
        self.next_state_id = 0
        self.transitions = set()
        self.labels = {}  # state -> (prefix expression, suffix expression)
        self.symbol_end_states = set()

    def new_state(self):
        state = self.next_state_id
        self.next_state_id += 1
        return state

    def add_transition(self, source, symbol, destination):
        self.transitions.add((source, symbol, destination))

    def peek(self):
        return self.pattern[self.position] if self.position < len(self.pattern) else None

    def create_symbol_fragment(self, symbol):
        """a: create two states connected by a literal symbol."""
        start, end = self.new_state(), self.new_state()
        self.add_transition(start, symbol, end)
        self.labels[start] = (EPSILON, symbol)
        self.labels[end] = (symbol, EPSILON)
        self.symbol_end_states.add(end)
        return Fragment(start, end, symbol, {start, end})

    def concatenate_fragments(self, left, right):
        """ab: connect the left exit to the right entrance by epsilon."""
        for state in left.states:
            prefix, suffix = self.labels[state]
            self.labels[state] = (prefix, suffix + right.expression)
        for state in right.states:
            prefix, suffix = self.labels[state]
            self.labels[state] = (left.expression + prefix, suffix)
        self.add_transition(left.end, EPSILON, right.start)
        return Fragment(left.start, right.end,
                        left.expression + right.expression, left.states | right.states)

    def union_fragments(self, left, right):
        """a+b: add a common entrance and exit with epsilon branches."""
        start, end = self.new_state(), self.new_state()
        expression = '(' + left.expression + '+' + right.expression + ')'
        self.labels[start] = (EPSILON, expression)
        self.labels[end] = (expression, EPSILON)
        self.add_transition(start, EPSILON, left.start)
        self.add_transition(start, EPSILON, right.start)
        self.add_transition(left.end, EPSILON, end)
        self.add_transition(right.end, EPSILON, end)
        return Fragment(start, end, expression, left.states | right.states | {start, end})

    def repeat_fragment(self, fragment):
        """a*: allow zero or more repetitions using epsilon transitions."""
        start, end = self.new_state(), self.new_state()
        inner = fragment.expression
        expression = (inner if len(inner) == 1 else '(' + inner + ')') + '*'
        for state in fragment.states:
            prefix, suffix = self.labels[state]
            self.labels[state] = (expression + prefix, suffix + expression)
        self.labels[start] = (EPSILON, expression)
        self.labels[end] = (expression, EPSILON)
        self.add_transition(start, EPSILON, fragment.start)
        self.add_transition(start, EPSILON, end)
        self.add_transition(fragment.end, EPSILON, fragment.start)
        self.add_transition(fragment.end, EPSILON, end)
        return Fragment(start, end, expression, fragment.states | {start, end})

    def parse_atom(self):
        """Read a single literal or parenthesized expression."""
        token = self.peek()
        if token is None:
            raise ValueError('Missing operand')
        self.position += 1
        if token == '(':
            fragment = self.parse_union()
            if self.peek() != ')':
                raise ValueError('Missing closing parenthesis')
            self.position += 1
            return fragment
        if not token.isascii() or not token.isalnum():
            raise ValueError('Expected a letter or digit, found ' + repr(token))
        return self.create_symbol_fragment(token)

    def parse_repetition(self):
        fragment = self.parse_atom()
        while self.peek() == '*':
            self.position += 1
            fragment = self.repeat_fragment(fragment)
        return fragment

    def parse_concatenation(self):
        fragment = self.parse_repetition()
        while self.peek() not in (None, '+', ')'):
            fragment = self.concatenate_fragments(fragment, self.parse_repetition())
        return fragment

    def parse_union(self):
        fragment = self.parse_concatenation()
        while self.peek() == '+':
            self.position += 1
            fragment = self.union_fragments(fragment, self.parse_concatenation())
        return fragment

    def build(self):
        fragment = self.parse_union()
        if self.peek() is not None:
            raise ValueError('Unexpected token: ' + self.peek())
        automaton = NFA(fragment.states, fragment.start, {fragment.end}, self.transitions)
        return automaton, self.labels, self.symbol_end_states


def build_thompson_nfa(pattern):
    """Return the epsilon-NFA, its labels, and its literal-edge destinations."""
    return ThompsonBuilder(pattern).build()


# PART 2: RUN AN NFA

def epsilon_closure(automaton, states):
    """Follow zero or more epsilon transitions; avoid revisiting states."""
    reachable = set(states)
    pending = list(states)
    while pending:
        current = pending.pop()
        for source, symbol, destination in automaton.transitions:
            if source == current and symbol == EPSILON and destination not in reachable:
                reachable.add(destination)
                pending.append(destination)
    return reachable


def move_to_next_states(automaton, active_states, symbol):
    """Take all matching transitions, including epsilon paths before/after."""
    before = epsilon_closure(automaton, active_states)
    destinations = {destination for source, label, destination in automaton.transitions
                    if source in before and label == symbol}
    return epsilon_closure(automaton, destinations)


def accepts_string(automaton, text):
    """Accept iff at least one final state is active after the entire input."""
    active_states = epsilon_closure(automaton, {automaton.start_state})
    for symbol in text:
        active_states = move_to_next_states(automaton, active_states, symbol)
    return bool(active_states & automaton.final_states)


# PART 3: PAPER'S CONSTRUCTION AND STATE REDUCTION

def build_position_automaton(thompson, symbol_end_states):
    """Keep the initial state and each literal occurrence's destination.
    Replace epsilon paths followed by a symbol with direct symbol transitions.
    """
    states = symbol_end_states | {thompson.start_state}
    final_states = set()
    transitions = set()
    for state in states:
        reachable = epsilon_closure(thompson, {state})
        if reachable & thompson.final_states:
            final_states.add(state)
        for source, symbol, destination in thompson.transitions:
            if source in reachable and symbol != EPSILON:
                transitions.add((state, symbol, destination))
    return NFA(states, thompson.start_state, final_states, transitions)


def normalize_label(label):
    """Normalize redundant parentheses, not arbitrary regex equivalence."""
    while re.search(r'\(\(([^()]*)\)\)', label):
        label = re.sub(r'\(\(([^()]*)\)\)', r'(\1)', label)
    return label


def group_states_by(states, key):
    """Return groups whose states have identical keys."""
    groups = defaultdict(list)
    for state in sorted(states):
        groups[key(state)].append(state)
    return list(groups.values())


def merge_states(automaton, groups):
    """Build a quotient automaton from an already justified partition.
    This helper does NOT establish whether an arbitrary merge is safe.
    """
    state_mapping = {state: group_id for group_id, group in enumerate(groups) for state in group}
    if set(state_mapping) != automaton.states or sum(map(len, groups)) != len(automaton.states):
        raise ValueError('Groups must partition all states exactly once')
    return NFA(set(state_mapping.values()), state_mapping[automaton.start_state],
               {state_mapping[state] for state in automaton.final_states},
               {(state_mapping[source], symbol, state_mapping[destination])
                for source, symbol, destination in automaton.transitions})


def build_prefix_automaton(position_automaton, labels):
    """PreEA: group position states with matching structural prefix labels."""
    groups = group_states_by(position_automaton.states,
                             lambda state: normalize_label(labels[state][0]))
    return merge_states(position_automaton, groups), groups


def build_suffix_automaton(position_automaton, labels):
    """SufEA: group position states with matching structural suffix labels."""
    groups = group_states_by(position_automaton.states,
                             lambda state: normalize_label(labels[state][1]))
    return merge_states(position_automaton, groups), groups


def build_unified_automaton(position_automaton, labels, prefix_groups, suffix_groups):
    """UniEA: start from the smaller partition (suffix wins ties).
    Merge only singleton groups by the other label. Preserve composite groups.
    """
    if len(prefix_groups) < len(suffix_groups):
        base_groups, other_label_index = prefix_groups, 1
    else:
        base_groups, other_label_index = suffix_groups, 0
    combined_groups = []
    singleton_groups = defaultdict(list)
    for group in base_groups:
        if len(group) == 1:
            state = group[0]
            key = normalize_label(labels[state][other_label_index])
            singleton_groups[key].append(state)
        else:
            combined_groups.append(group)
    combined_groups.extend(singleton_groups.values())
    return merge_states(position_automaton, combined_groups)


def reduce_equivalent_states(automaton):
    """Repeatedly merge states with equal final status and outgoing edges.
    This is a sufficient merge criterion, not general minimum-NFA computation.
    """
    while True:
        def state_signature(state):
            outgoing = frozenset((symbol, destination)
                                 for source, symbol, destination in automaton.transitions
                                 if source == state)
            return state in automaton.final_states, outgoing

        groups = group_states_by(automaton.states, state_signature)
        if len(groups) == len(automaton.states):
            return automaton
        automaton = merge_states(automaton, groups)


def build_all_automata(pattern):
    """Main research pipeline: return the six equivalent constructions."""
    thompson, labels, symbol_end_states = build_thompson_nfa(pattern)
    position = build_position_automaton(thompson, symbol_end_states)
    prefix, prefix_groups = build_prefix_automaton(position, labels)
    suffix, suffix_groups = build_suffix_automaton(position, labels)
    unified = build_unified_automaton(position, labels, prefix_groups, suffix_groups)
    reduced = reduce_equivalent_states(unified)
    return {'Thompson': thompson, 'Position': position, 'PreEA': prefix,
            'SufEA': suffix, 'UniEA': unified, 'Reduced': reduced}


# PART 4: VALIDATION

def run_tests():
    patterns = [EXAMPLE, '(a+b)*abb', 'a*b', '(ab)*', 'a+b', 'a*',
                '(a+b)(a+b)', '(a*+b)*', '(ab+ba)*', 'a', '(a+b)*']
    pairs = 0
    for pattern in patterns:
        automata = build_all_automata(pattern)
        for length in range(7):
            for letters in product('ab', repeat=length):
                text = ''.join(letters)
                expected = re.fullmatch(pattern.replace('+', '|'), text) is not None
                for name, automaton in automata.items():
                    assert accepts_string(automaton, text) == expected, (pattern, text, name)
                    if name != 'Thompson':
                        assert all(symbol != EPSILON for _, symbol, _ in automaton.transitions)
                pairs += 1
        assert len(automata['UniEA'].states) <= min(len(automata['PreEA'].states),
                                                   len(automata['SufEA'].states))
    counts = [len(model.states) for model in build_all_automata(EXAMPLE).values()]
    assert counts == [26, 8, 5, 6, 4, 2], counts
    for invalid in ['', 'a+', '(ab', 'a)', '*a', 'a?']:
        try:
            build_all_automata(invalid)
        except ValueError:
            continue
        raise AssertionError('Invalid regex accepted: ' + invalid)
    print(f'PASS: {pairs:,} pattern/string pairs; {pairs*6:,} acceptance checks.')
    print('PASS: all non-Thompson automata are epsilon-free.')
    print('PASS: six invalid patterns rejected.')
    print('PASS: original paper state counts reproduced:', counts)


def run_demo():
    print('Regular expression:', EXAMPLE)
    for name, automaton in build_all_automata(EXAMPLE).items():
        print(f'{name:10} {len(automaton.states):2} states | '
              f'aabb: {accepts_string(automaton, "aabb")} | '
              f'aba: {accepts_string(automaton, "aba")}')


# PART 5: GRAPHICAL INTERFACE (separate from automata algorithms)
class NFAApplication:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.root = root
        root.title('Prefix / Suffix NFA Lab')
        root.geometry('1100x760')
        self.pattern = tk.StringVar(value=EXAMPLE)
        self.input_text = tk.StringVar(value='aabb')
        self.mode = tk.StringVar(value='UniEA')
        self.status = tk.StringVar()
        self.automata = {}
        self.active_states = set()
        self.input_index = 0

        toolbar = ttk.Frame(root, padding=10)
        toolbar.pack(fill='x')
        ttk.Label(toolbar, text='Regex').pack(side='left')
        ttk.Entry(toolbar, textvariable=self.pattern, width=28).pack(side='left', padx=4)
        ttk.Label(toolbar, text='Input').pack(side='left')
        ttk.Entry(toolbar, textvariable=self.input_text, width=14).pack(side='left', padx=4)
        ttk.Button(toolbar, text='Build', command=self.build).pack(side='left')
        selector = ttk.Combobox(toolbar, textvariable=self.mode, state='readonly', width=12,
                                values=['Thompson', 'Position', 'PreEA', 'SufEA', 'UniEA', 'Reduced'])
        selector.pack(side='left', padx=4)
        selector.bind('<<ComboboxSelected>>', self.reset)
        ttk.Button(toolbar, text='Reset', command=self.reset).pack(side='left')
        ttk.Button(toolbar, text='Next', command=self.next_symbol).pack(side='left')
        ttk.Button(toolbar, text='Run all', command=self.run_all).pack(side='left')
        self.canvas = tk.Canvas(root, bg='#101b2d', height=550)
        self.canvas.pack(fill='both', expand=True)
        ttk.Label(root, textvariable=self.status, padding=10, wraplength=1050).pack()
        self.input_text.trace_add('write', self.reset)
        self.canvas.bind('<Configure>', self.draw)
        root.after(100, self.build)

    def selected_automaton(self):
        return self.automata[self.mode.get()]

    def build(self):
        from tkinter import messagebox
        try:
            self.automata = build_all_automata(self.pattern.get())
        except ValueError as error:
            messagebox.showerror('Invalid regular expression', str(error))
            return
        self.reset()

    def reset(self, *_):
        if not self.automata:
            return
        self.input_index = 0
        automaton = self.selected_automaton()
        self.active_states = epsilon_closure(automaton, {automaton.start_state})
        self.draw()

    def next_symbol(self):
        if not self.automata:
            return
        text = self.input_text.get()
        if self.input_index < len(text):
            symbol = text[self.input_index]
            self.active_states = move_to_next_states(self.selected_automaton(), self.active_states, symbol)
            self.input_index += 1
        self.draw()

    def run_all(self):
        if not self.automata:
            return
        text = self.input_text.get()
        while self.input_index < len(text):
            self.active_states = move_to_next_states(self.selected_automaton(), self.active_states,
                                                    text[self.input_index])
            self.input_index += 1
        self.draw()

    def draw(self, *_):
        if not self.automata:
            return
        automaton = self.selected_automaton()
        self.canvas.delete('all')
        states = sorted(automaton.states)
        width = max(self.canvas.winfo_width(), 400)
        height = max(self.canvas.winfo_height(), 300)
        radius_x = width * .39
        radius_y = height * .34
        positions = {state: (width/2 + radius_x*math.cos(2*math.pi*i/len(states)),
                             height/2 + radius_y*math.sin(2*math.pi*i/len(states)))
                     for i, state in enumerate(states)}
        edge_labels = defaultdict(list)
        for source, symbol, destination in sorted(automaton.transitions):
            edge_labels[source, destination].append(symbol or '\u03b5')
        for (source, destination), labels in edge_labels.items():
            self.draw_edge(source, destination, positions, ','.join(labels), edge_labels)
        for state, (x, y) in positions.items():
            self.draw_state(state, x, y, automaton)
        counts = ' | '.join(f'{name}: {len(model.states)}' for name, model in self.automata.items())
        progress = f'{self.input_index}/{len(self.input_text.get())}'
        result = ''
        if self.input_index == len(self.input_text.get()):
            result = 'ACCEPTED' if self.active_states & automaton.final_states else 'REJECTED'
        self.status.set(f'{counts}   |   {progress}   {result}')

    def draw_edge(self, source, destination, positions, label, edge_labels):
        x1, y1 = positions[source]
        x2, y2 = positions[destination]
        if source == destination:
            # Draw a curved self-loop with an arrowhead.
            self.canvas.create_line(x1-13, y1-13, x1-32, y1-48, x1+32, y1-48,
                                    x1+13, y1-13, smooth=True, arrow='last',
                                    fill='#9adbe8', width=2)
            self.canvas.create_text(x1, y1-49, text=label, fill='white')
            return
        distance = math.hypot(x2-x1, y2-y1)
        dx, dy = (x2-x1)/distance, (y2-y1)/distance
        offset = 10 if (destination, source) in edge_labels else 0
        self.canvas.create_line(x1+dx*20-dy*offset, y1+dy*20+dx*offset,
                                x2-dx*23-dy*offset, y2-dy*23+dx*offset,
                                arrow='last', fill='#9adbe8')
        self.canvas.create_text((x1+x2)/2-dy*(offset+10), (y1+y2)/2+dx*(offset+10),
                                text=label, fill='white')

    def draw_state(self, state, x, y, automaton):
        color = '#15806c' if state in self.active_states else '#253954'
        self.canvas.create_oval(x-19, y-19, x+19, y+19, fill=color, outline='#9adbe8', width=2)
        if state in automaton.final_states:
            self.canvas.create_oval(x-15, y-15, x+15, y+15, outline='white')
        self.canvas.create_text(x, y, text=str(state), fill='white')
        if state == automaton.start_state:
            self.canvas.create_text(x, y+30, text='START', fill='#fbbf24')


def launch_gui():
    import tkinter as tk
    root = tk.Tk()
    NFAApplication(root)
    root.mainloop()


if __name__ == '__main__':
    if '--test' in sys.argv:
        run_tests()
    elif '--demo' in sys.argv:
        run_demo()
    else:
        launch_gui()
