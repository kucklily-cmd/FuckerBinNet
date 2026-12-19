#!/usr/bin/env python3
"""Fix Lookahead for PyTorch 2.x without breaking __init__."""
from pathlib import Path

UTILS = Path('/data/TeamMember/lm/sy/project/GeoSeg-main/tools/utils.py')
text = UTILS.read_text()

# Revert broken super().__init__ patch if present
broken = (
    '        """@TODO: Docs. Contribution is welcome."""\n'
    '        super(Lookahead, self).__init__(optimizer.param_groups, defaults=optimizer.defaults)\n'
    '        self.optimizer = optimizer'
)
fixed_init = (
    '        """@TODO: Docs. Contribution is welcome."""\n'
    '        self.optimizer = optimizer\n'
    '        from collections import OrderedDict\n'
    '        for _attr in (\n'
    '            "_optimizer_load_state_dict_pre_hooks",\n'
    '            "_optimizer_load_state_dict_post_hooks",\n'
    '            "_optimizer_state_dict_pre_hooks",\n'
    '            "_optimizer_state_dict_post_hooks",\n'
    '        ):\n'
    '            setattr(self, _attr, OrderedDict())'
)
if broken in text:
    text = text.replace(broken, fixed_init, 1)
    print('fixed __init__ (removed super, added hooks)')
elif 'setattr(self, _attr, OrderedDict())' in text and 'self.optimizer = optimizer' in text:
    print('__init__ already ok')
else:
    plain = (
        '        """@TODO: Docs. Contribution is welcome."""\n'
        '        self.optimizer = optimizer'
    )
    if plain in text:
        text = text.replace(plain, fixed_init, 1)
        print('patched plain __init__')
    else:
        raise SystemExit('__init__ anchor not found')

UTILS.write_text(text)
print('done')
