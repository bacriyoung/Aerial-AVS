"""Conservative local evaluation adapter derived from published S9 definitions.

This is NOT an official UAVScenes evaluator. It is not imported by inference.
Ambiguous scene words stay unknown; no point annotations determine these rules.
"""
GROUPS={
 1:['roof','rooftop','building roof'],
 2:['dirt road','unpaved road','unmarked motor road'],
 3:['paved road','marked motor road'],
 4:['river','sea','ocean'],
 5:['pool','swimming pool','water storage pool'],
 6:['bridge'],9:['container','shipping container'],10:['airstrip','runway','airport runway'],
 11:['traffic barrier','road barrier','guardrail'],
 13:['green field','grass','tree','trees','forest','woodland','farmland','cropland','lawn','vegetation','grassland','shrub','bush'],
 14:['wild field','bare ground','bare land','barren land','sparsely vegetated ground'],
 15:['solar panel','solar board','photovoltaic panel'],16:['umbrella','parasol'],17:['transparent roof','glass roof'],
 18:['car park','parking lot','parking area'],19:['paved walk','sidewalk','walkway','pedestrian path'],
 20:['sedan','car','suv','mpv','hatchback','station wagon'],24:['truck','lorry','cargo truck']
}
def anchors():
 from aerial_avs.map_anchor.evidence import clean_term
 return {clean_term(t):cid for cid,terms in GROUPS.items() for t in terms}
