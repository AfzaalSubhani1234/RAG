from pypdf import PdfReader
reader=PdfReader(r'C:\Users\DELL\Desktop\rag\Bestway_Hospital_Knowledge_Base.pdf')

text=" "

for page in reader.pages:
    text += page.extract_text() or " "

print(text[:500])


    