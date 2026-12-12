"""Evidence-based learning priorities; stars describe importance, not ability."""


def build_roadmap(role):
    gaps = []
    for item in role.get('essential_skills', []):
        current = item.get('candidate_level', 0)
        if current >= item.get('expected_level', 1):
            continue
        stars = {'Essential': 5, 'Important': 4, 'Helpful': 3}.get(item.get('importance'), 3)
        gaps.append({'skill': item['skill'], 'stars': stars,
                     'status': 'Not evidenced in resume' if current == 0 else 'Further evidence or practice recommended',
                     'reason': item.get('level_reason', ''), 'importance': item.get('importance', 'Helpful')})
    for item in role.get('skill_improvement_recommendations', []):
        if not any(g['skill'].casefold() == item['skill'].casefold() for g in gaps):
            gaps.append({'skill': item['skill'], 'stars': 2, 'status': 'Optional growth skill',
                         'reason': item.get('suggested_project', ''), 'importance': 'Optional'})
    # General foundation dependencies. Other skills retain their model priority;
    # this list orders learning, it does not add unsupported requirements.
    prerequisites = {'machine learning': ['python', 'statistics'], 'deep learning': ['machine learning'],
                     'power bi': ['excel', 'sql'], 'tableau': ['sql'], 'react': ['javascript'],
                     'kubernetes': ['docker'], 'docker': ['linux']}
    by_name = {g['skill'].casefold(): g for g in gaps}
    ordered, visiting, visited = [], set(), set()
    def visit(gap):
        key = gap['skill'].casefold()
        if key in visited or key in visiting:
            return
        visiting.add(key)
        for name in prerequisites.get(key, []):
            if name in by_name:
                visit(by_name[name])
        visiting.remove(key)
        visited.add(key)
        ordered.append(gap)
    for gap in sorted(gaps, key=lambda g: -g['stars']):
        visit(gap)
    steps = []
    for i, gap in enumerate(ordered, 1):
        skill = gap['skill']
        steps.append({'phase': f'Step {i}: {skill}', 'skills': [skill],
                      'objective': f'Learn the fundamentals of {skill}, then apply them to a task relevant to {role["role_title"]}.',
                      'completion_check': 'Produce a worked example, explain your choices, and document the result.',
                      'stars': gap['stars']})
    steps.append({'phase': 'Portfolio project', 'skills': [],
                  'objective': f'Combine the relevant skills in a realistic {role["role_title"]} project.',
                  'completion_check': 'Publish a case study describing the problem, approach, results and limitations.'})
    return ordered, steps
