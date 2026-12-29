def classify_measurement(value, low, high):
    if value is None:
        return 'missing'
    if value < low:
        return 'below'
    if value > high:
        return 'above'
    if value == low or value == high:
        return 'boundary'
    return 'inside'

def clamp_measurement(value, low, high):
    return max(low, min(value, high))
