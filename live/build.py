m=open('model.json').read(); f=open('features.js').read()
open('index.html','w').write(open('page.html').read().replace('/*FEATURES*/',f).replace('/*MODEL*/',m))
