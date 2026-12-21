import unittest
from pathlib import Path
import sys
from openchat import Template, Answer, arguments
from chat.chat import encode_prompt

class Chat(unittest.TestCase):
    def setUp(self):
        self.schema={'edit':dict(properties=dict(file={'type':'string'},n={'type':'integer'}),required=['file'])}
    def parse(self,text):
        ans=Answer(template.tok,self.schema)
        for t in template.tok.encode(text,add_special_tokens=False).ids:
            ans.push(t)
        return ans
    def test_unicode(self):
        ans=self.parse(' to=self<|message|>internal<|eom|><|start|>assistant to=user<|message|>ok 🐭<|eot|>')
        self.assertEqual(''.join(ans.text),'ok 🐭')
    def test_tool(self):
        base=' to=edit<|message|><atem:function_calls>\n<atem:invoke name="edit">\n<atem:parameter name="file">a < b && x</atem:parameter>\n<atem:parameter name="n">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
        self.assertFalse(self.parse(base).finished)
        ans=self.parse(base+'<|eot|>')
        self.assertEqual(ans.calls,[dict(name='edit',arguments='{"file":"a < b && x","n":2}')])
        for x in [base.replace('to=edit','to=other'),base.replace('name="edit"','name="other"'),base.replace('name="n"','name="file"'),base+'garbage']:
            with self.assertRaises(ValueError):
                self.parse(x+'<|eot|>')
    def test_template(self):
        ids,_=template.prompt({'messages':[dict(role='user',content='hi')]},'medium')
        self.assertEqual(ids,encode_prompt(model,'hi','medium',None)[1])
        with self.assertRaises(ValueError):
            template.prompt({'messages':[dict(role='user',content=[dict(type='image_url')])]},'low')
        msgs=[dict(role='user',content='hello'),dict(role='assistant',tool_calls=[dict(id='id1',function=dict(name='edit',arguments='{"file":"a"}'))]),dict(role='tool',tool_call_id='id1',content='saved')]
        ids,_=template.prompt(dict(messages=msgs),'low')
        self.assertIn('<tool_output name="functions.edit">',template.tok.decode(ids,skip_special_tokens=False))
if __name__=='__main__':
    model=Path(sys.argv.pop())
    template=Template(model)
    unittest.main()
