from LLMEncoder import *
import time
import os
test=os.urandom(10)
start = time.time()
test1=hide_full_text(test)
end=time.time()
print(test1)
print()
print("Time taken ", (end-start))
