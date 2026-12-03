def append(state, kind, run, **details):
    event = {'seq':len(state['events'])+1,'clock':state['clock'],'kind':kind,'run':run,**details}
    state['events'].append(event)
    return event
