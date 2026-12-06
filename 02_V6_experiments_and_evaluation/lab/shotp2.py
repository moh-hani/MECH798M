import asyncio,sys
from playwright.async_api import async_playwright
only=[int(x) for x in sys.argv[1:]]
async def main():
  async with async_playwright() as p:
    b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
    pg=await b.new_page(viewport={'width':1600,'height':900});errs=[];pg.on('pageerror',lambda e:errs.append(str(e)));pg.on('console',lambda m:errs.append(m.text) if m.type=='error' else None)
    await pg.goto('file://'+__import__('os').path.abspath('lab/CFD_PINN_Presentation_v2.html')+'');await pg.wait_for_timeout(2000)
    n=await pg.evaluate("document.querySelectorAll('.slide').length");print('slides',n)
    for i in range(n):
      if only and (i+1) not in only: continue
      await pg.evaluate(f"PRES.show({i})");await pg.wait_for_timeout(2500 if i in (2,12,14) else 600)
      if await pg.evaluate("!!document.querySelector('.slide.active #pPlay')"):
        await pg.click('#pPlay');await pg.wait_for_timeout(10000)
      await pg.screenshot(path=f'q{i+1:02d}.png')
    # overflow check
    ov=await pg.evaluate("""[...document.querySelectorAll('.slide')].map((s,i)=>{s.classList.add('active');const r=s.getBoundingClientRect();let bad=[];s.querySelectorAll('*').forEach(e=>{if(e.closest('aside'))return;const q=e.getBoundingClientRect();if(!e.closest('.foot')&&q.width&&(q.bottom>r.bottom-40||q.right>r.right+1))bad.push(e.tagName+'.'+e.className+':'+Math.round(q.bottom-r.top))});s.classList.remove('active');return [i+1,bad.slice(0,4)]}).filter(x=>x[1].length)""")
    print('overflow',ov);print('ERR',errs);await b.close()
asyncio.run(main())
