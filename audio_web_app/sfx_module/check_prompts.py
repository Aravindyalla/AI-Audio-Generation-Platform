from data.sfx_data import SFX_DATA
missing = []
for category, subcats in SFX_DATA.items():
    for subcat, prompts in subcats.items():
        for prompt_key, prompt_val in prompts.items():
            if not prompt_val or not isinstance(prompt_val, str) or prompt_val.strip() == '':
                missing.append(f'{category} -> {subcat} -> {prompt_key}: \"{prompt_val}\"')
if missing:
    print('Missing or empty prompts:')
    for m in missing:
        print(m)
else:
    print('All prompts are present and non-empty.')