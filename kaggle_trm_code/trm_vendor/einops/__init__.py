def rearrange(t, pattern: str, **kwargs):
    # Minimal shim for the two patterns used by TRM layers:
    # 'B S H D -> B H S D' and 'B H S D -> B S H D'
    p = pattern.replace(' ', '')
    if p == 'BSHD->BHSD':
        return t.permute(0, 2, 1, 3)
    if p == 'BHSD->BSHD':
        return t.permute(0, 2, 1, 3)
    raise NotImplementedError(f"einops.rearrange pattern not supported: {pattern}")

