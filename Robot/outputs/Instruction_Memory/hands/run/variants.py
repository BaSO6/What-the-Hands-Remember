def move(word,extra,k):
    assert len(word.split('=')[-1])==7 and len(extra)==3 and 0<=k<=3
    return word[:11]+extra[:k]+word[11:]+extra[k:]
def trim(word):
    return word[:11]+'|'+word.split('|')[1]+'|'
