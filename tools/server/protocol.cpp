#include "native.hpp"
namespace ks {
namespace {
const S prompt=R"TOOLS(# Tools

You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function=FUNCTION_NAME>
<parameter=PARAMETER_NAME>
PARAMETER_VALUE
</parameter>
</function>
</tool_call>
Use one parameter block per argument. Use raw text for strings and JSON for other values.)TOOLS";
const S open="<tool_call>",close="</tool_call>";
bool contains(const V& set,const V& v){
 if(!set.is_array())return set==v;
 return std::ranges::find(set.as_array(),v)!=set.as_array().end();
}
// Preserve 64-bit integer bounds even on targets where long double is binary64.
int numeric_order(const V& a,const V& b){
 if(a.is_double()&&b.is_double())return (a.as_double()>b.as_double())-(a.as_double()<b.as_double());
 if(a.is_double())return -numeric_order(b,a);
 auto integer=[](const V& x)->__int128{return x.is_int64()?__int128(x.as_int64()):__int128(x.as_uint64());};
 const auto x=integer(a);
 if(!b.is_double()){const auto y=integer(b);return (x>y)-(x<y);}
 double d=b.as_double();
 if(d>=0x1p64)return -1;
 if(d< -0x1p63)return 1;
 const auto y=__int128(d);
 if(x!=y)return x>y?1:-1;
 return (std::trunc(d)>d)-(std::trunc(d)<d);
}
void spec(O&o,int strict){
 for(const auto& [name,value]:o)if(value.is_null())check(name=="const"||name=="default","schema null");
 keys(o,"type properties description required enum items additionalProperties title default minimum maximum minItems maxItems anyOf const examples");
 for(auto key:{"minimum","maximum"})if(auto v=o.if_contains(key))
     check(v->is_number()&&std::isfinite(v->to_number<double>()),key);
 for(auto key:{"minItems","maxItems"})if(auto v=o.if_contains(key))
     check(v->is_uint64()||(v->is_int64()&&v->as_int64()>=0),key);
 if(o.contains("minimum")&&o.contains("maximum"))
     check(numeric_order(o.at("minimum"),o.at("maximum"))<=0,"numeric bounds");
 if(o.contains("minItems")&&o.contains("maxItems"))
     check(o.at("minItems").to_number<size_t>()<=o.at("maxItems").to_number<size_t>(),"item bounds");
 for(auto key:{"enum","anyOf"})if(auto a=o.if_contains(key))check(a->is_array()&&!a->as_array().empty(),key);
 if(auto a=o.if_contains("additionalProperties")) check(a->is_bool()||a->is_object(),"additionalProperties");
 auto kinds=get(o,"type",A{});if(!kinds.is_array())kinds=A{kinds};
 check(!o.contains("type")||!kinds.as_array().empty(),"type");
 std::set<S> types;
 for(auto& k:kinds.as_array())check(contains(A{"null","integer","boolean","number","object","array","string"},k)&&types.insert(str(k)).second,"type");
 auto props=get(o,"properties",O{});A names;
 for(auto&[k,v]:props.as_object()){names.emplace_back(k);spec(v.as_object(),strict);}
 if(o.contains("properties"))o["properties"]=props;
 auto req=get(o,"required",A{});
 std::set<S> fields;
 for(auto&x:req.as_array())check(contains(names,x)&&fields.insert(str(x)).second,"required");
 if(auto a=o.if_contains("additionalProperties");a&&!a->is_bool())spec(a->as_object(),strict);
 if(contains(kinds,"object")||o.contains("properties")||o.contains("required")||o.contains("additionalProperties")){
 if(strict<0){o["required"]=names;o["additionalProperties"]=false;}
 if(strict>0){check(get(o,"additionalProperties")==false,"strict");for(auto&k:names)check(contains(req,k),"strict");}
 }
 if(auto a=o.if_contains("anyOf"))for(auto&v:a->as_array())spec(v.as_object(),strict);
 if(auto a=o.if_contains("items"))spec(a->as_object(),strict);
}
bool valid(const V&v,const O&o){
 if(auto k=o.if_contains("type");k&&!contains(*k,v.is_object()?"object":v.is_string()?"string":v.is_array()?"array":v.is_bool()?"boolean":v.is_null()?"null":"number")&&
 !((v.is_int64()||v.is_uint64())&&contains(*k,"integer")))return false;
 if(auto a=o.if_contains("anyOf");a&&!std::ranges::any_of(a->as_array(),[&](auto&x){return valid(v,x.as_object());}))return false;
 if(auto a=o.if_contains("enum");a&&!contains(*a,v))return false;
 if(auto a=o.if_contains("const");a&&v!=*a)return false;
 if(v.is_object()){
 auto props=get(o,"properties",O{}),extra=get(o,"additionalProperties",true),req=get(o,"required",A{});
 for(auto&k:req.as_array())if(!v.as_object().contains(str(k)))return false;
 for(auto&[k,x]:v.as_object()){
 auto a=props.as_object().if_contains(k);
 if(a?!valid(x,a->as_object()):extra!=true&&(!extra.is_object()||!valid(x,extra.as_object())))return false;
 }}
 if(v.is_array()){
 auto n=v.as_array().size();
 if(n<get(o,"minItems",0).to_number<size_t>()||n>get(o,"maxItems",SIZE_MAX).to_number<size_t>())return false;
 if(auto a=o.if_contains("items"))for(auto&x:v.as_array())if(!valid(x,a->as_object()))return false;
 }
 if(v.is_number())return (!v.is_double()||std::isfinite(v.as_double()))&&
     (!o.contains("minimum")||numeric_order(v,o.at("minimum"))>=0)&&
     (!o.contains("maximum")||numeric_order(v,o.at("maximum"))<=0);
 return true;
}
S content(const V&v){
 if(v.is_string())return str(v);S s;
 for(auto&x:v.as_array()){check(contains(A{"input_text","text","output_text"},x.at("type")),"content");s+=str(x.at("text"));}return s;
}
}
Request::Request(const O& b,bool c,bool native,image_grid::VisionProfile profile):chat(c){
 keys(b,"model stream temperature top_p tools tool_choice parallel_tool_calls store metadata prompt_cache_key user stream_options "s+
 (chat?"messages max_tokens max_completion_tokens n reasoning_effort":"input instructions max_output_tokens include text client_metadata truncation background reasoning previous_response_id"));
 model=field(b,"model");check(!model.empty(),"model");
 stream=get(b,"stream",false).as_bool();parallel=get(b,"parallel_tool_calls",true).as_bool();
 auto options=get(b,"stream_options",O{});
 check(options.is_object(),"stream_options");
 keys(options.as_object(),"include_usage","stream_options.");
 auto includeUsage=get(options.as_object(),"include_usage",false);
 check(includeUsage.is_bool(),"stream_options.include_usage");
 usage=includeUsage.as_bool();
 check(get(b,"store",false)==false&&get(b,"background",false)==false&&get(b,"previous_response_id").is_null()&&get(b,"n",1)==1&&field(b,"truncation","disabled")=="disabled","options");
 if(chat){
   auto effort=field(b,"reasoning_effort","none");
   check(effort=="none"||effort=="medium","reasoning_effort");
   reasoning=effort=="medium";
 }
 if(auto option=b.if_contains("reasoning");option&&!option->is_null()){
   check(option->is_object(),"reasoning");
   keys(option->as_object(),"effort","reasoning.");
   check(get(option->as_object(),"effort","none").is_string(),"reasoning.effort");
   auto effort=field(option->as_object(),"effort","none");
   check(effort=="none"||effort=="medium","reasoning.effort");
   reasoning=effort=="medium";
 }
 auto inc=get(b,"include",A{});check(inc==A{}||inc==A{"reasoning.encrypted_content"},"include");
 auto text=get(b,"text",O{});
 check(text.is_object(),"text");
 keys(text.as_object(),"format","text.");
 auto format=get(text.as_object(),"format",O{});
 check(format.is_object(),"text.format");
 keys(format.as_object(),"type","text.format.");
 check(get(format.as_object(),"type","text")=="text","text.format.type");
 auto cap=get(b,chat?"max_completion_tokens":"max_output_tokens",get(b,"max_tokens"));
 limit=cap.is_null()?0:cap.to_number<int>();check(cap.is_null()||((cap.is_int64()||cap.is_uint64())&&limit>0&&limit<=131072),"max_tokens");
 temperature=get(b,"temperature",0).to_number<double>();top=get(b,"top_p",1).to_number<double>();
 check(temperature>=0&&temperature<=2&&top>0&&top<=1,"sampling");
 auto add=[&](const V& tool,S ns,S path){
 check(tool.is_object(),path);
 const auto& t=tool.as_object();
 check(get(t,"type")=="function",path+".type");
 if(chat){
   keys(t,"type function",path+".");
   path+=".function";
   check(t.contains("function")&&t.at("function").is_object(),path);
 }
 const auto& f=chat?t.at("function").as_object():t;
 keys(f,chat?"name description parameters strict":"type name description parameters strict",path+".");
 check(get(f,"name").is_string(),path+".name");
 check(get(f,"description","").is_string(),path+".description");
 check(!f.contains("strict")||f.at("strict").is_bool(),path+".strict");
 auto name=ns+field(f,"name");check(std::regex_match(name,std::regex("[A-Za-z0-9_.-]{1,128}"))&&!tools.contains(name),path+".name");
 auto schema=get(f,"parameters",O{{"type","object"},{"properties",O{}}});
 check(schema.is_object()&&get(schema.as_object(),"type")=="object",path+".parameters");
 spec(schema.as_object(),f.contains("strict")?f.at("strict").as_bool():chat?0:-1);
 if(!ns.empty())namespaces.insert(name);
 tools[name]=O{{"name",name},{"description",field(f,"description")},{"parameters",schema}};
 };
 auto ts=get(b,"tools",A{});
 check(ts.is_array(),"tools");
 size_t index=0;
 for(auto&t:ts.as_array()){
 auto path="tools["+std::to_string(index++)+"]";
 if(!chat&&t.is_object()&&get(t.as_object(),"type")=="namespace"){
 keys(t.as_object(),"type name description tools",path+".");
 check(get(t.as_object(),"description","").is_string(),path+".description");
 check(get(t.as_object(),"name").is_string(),path+".name");
 auto ns=str(t.at("name"));check(std::regex_match(ns,std::regex("[A-Za-z0-9_-]+")),path+".name");
 check(t.as_object().contains("tools")&&t.at("tools").is_array(),path+".tools");
 size_t child=0;
 for(auto&f:t.at("tools").as_array())add(f,ns+".",path+".tools["+std::to_string(child++)+"]");
 }else add(t,"",path);
 }
 auto choice=get(b,"tool_choice","auto");
 if(choice.is_object()){
   keys(choice.as_object(),chat?"type function":"type name","tool_choice.");
   check(get(choice.as_object(),"type")=="function","tool_choice.type");
   if(chat){
     check(choice.as_object().contains("function")&&choice.at("function").is_object(),"tool_choice.function");
     keys(choice.at("function").as_object(),"name","tool_choice.function.");
   }
   auto name=get((chat?choice.at("function"):choice).as_object(),"name");
   check(name.is_string()&&tools.contains(str(name)),chat?"tool_choice.function.name":"tool_choice.name");
   forced=str(name);choice="required";
 }
 check(contains(A{"auto","none","required"},choice),"tool_choice");
 required=choice=="required";if(choice=="none")tools.clear();check(!required||!tools.empty(),"tools");
 std::vector<S> sys,func;
 if(auto x=b.if_contains("instructions");x&&!x->is_null())sys.push_back(content(*x));
 for(auto&[key,f]:tools)func.push_back(serialize(V(O{{"type","function"},{"function",f}})));
 if(!func.empty()){
 sys.push_back(S(prompt).replace(prompt.find("{}"),2,join(func,"\n")));
 if(required)sys.push_back(forced.empty()?"Respond with a tool call using the exact format above.":"Respond with a call to "+forced+" using the exact format above.");
 if(!parallel)sys.push_back("Call at most one function per turn.");
 }
 auto items=b.at(chat?"messages":"input");
 if(!chat&&items.is_string())items=A{O{{"role","user"},{"content",items}}};
 check(!items.as_array().empty(),"input");
 // Keep the original call ordinal even when results arrive out of order.
 // Random protocol IDs must not become part of the model's token history.
 std::map<S,size_t> pending;
 std::set<S> seen;
 size_t groupSize=0;
 struct Turn{S role;V value;std::vector<S>calls;};
 std::vector<Turn> turns;
 for(auto&v:items.as_array()){
 auto&o=v.as_object();auto kind=field(o,"type","message"),role=field(o,"role");A calls;
 if((chat&&role=="tool")||(!chat&&kind=="function_call_output")){
 auto call=pending.find(field(o,chat?"tool_call_id":"call_id"));
 check(call!=pending.end(),"call_id");
 auto result=content(o.at(chat?"content":"output"));
 if(groupSize>1)result="Result for tool call #"+std::to_string(call->second)+":\n"+result;
 pending.erase(call);
 turns.push_back({"tool",V(std::move(result)),{}});continue;
 }
 if(!chat&&kind=="function_call"){
 if(turns.empty()||turns.back().role!="assistant"){check(pending.empty(),"call_id");turns.push_back({"assistant","",{}});}
 calls.push_back(v);
 }else{
 check(pending.empty()&&kind=="message"&&contains(A{"user","system","assistant","developer"},V(role)),"role");
 auto value=get(o,"content");if(value.is_null()&&role=="assistant"&&o.contains("tool_calls"))value="";
 if(role=="developer")role="system";
 if(role=="system"&&turns.empty()){sys.push_back(content(value));continue;}
 if(role!="user"||!value.is_array())value=content(value);
 turns.push_back({role,value,{}});
 calls=get(o,"tool_calls",A{}).as_array();check(calls.empty()||(chat&&role=="assistant"),"tool_calls");
 }
 if(pending.empty())groupSize=0;
 for(auto&call:calls){
 auto id=str(call.at(chat?"id":"call_id"));check(!id.empty()&&seen.insert(id).second,"call_id");pending.emplace(id,++groupSize);
 auto&f=(chat?call.at("function"):call).as_object();
 auto args=j::parse(field(f,"arguments"));S name=field(f,"name");if(f.contains("namespace"))name=field(f,"namespace")+"."+name;
 S body="<function="+name+">\n";
 for(auto&[k,x]:args.as_object())body+="<parameter="+S(k)+">\n"+(x.is_string()?str(x):serialize(x))+"\n</parameter>\n";
 turns.back().calls.push_back(body+"</function>\n");
 }}
 check(pending.empty(),"call_id");
 if(!sys.empty())turns.insert(turns.begin(),Turn{"system",V(join(sys,"\n\n")),{}});
 auto part=[&](bool special,const S&t){segments.emplace_back(A{special,t});};
 for(auto&t:turns){
 part(true,"<|im_start|>"+t.role+"\n"+(t.role=="assistant"?"<think></think>":""));
 if(t.value.is_array()){
 S buf;
 for(auto&x:t.value.as_array()){
 if(contains(A{"input_text","text"},x.at("type")))buf+=str(x.at("text"));
 else{if(!buf.empty())part(false,buf);buf.clear();media.append(segments,x.as_object(),chat,native,profile);}
 }
 if(!buf.empty())part(false,buf);
 }else part(false,str(t.value));
 for(auto&call:t.calls){part(true,open+"\n");part(false,call);part(true,close);}
 part(true,(t.role=="tool"?"\n"s:""s)+"<|im_end|>\n");
 }
 part(true,reasoning?"<|im_start|>assistant\n<think>":"<|im_start|>assistant\n<think></think>");
}


A Request::calls(S raw)const{
 A result;
 size_t repaired=0;
 std::string_view rest(raw);
 auto ws=[&]{while(rest.size()&&isspace((unsigned char)rest.front()))rest.remove_prefix(1);};
 auto consume=[&](std::string_view tag){ws();check(rest.starts_with(tag),"tool_call");rest.remove_prefix(tag.size());};
 auto take=[&](std::string_view end){auto i=rest.find(end);check(i!=S::npos,"arguments");S x(rest.substr(0,i));rest.remove_prefix(i+end.size());return x;};
 ws();
 while(!rest.empty()){
 consume(open);consume("<function=");
 // Some Qwen4 outputs omit just the function opener's final '>'. Never
 // scan across the next tag or guess a name from a registered prefix.
 const auto end=rest.find_first_of("<>");
 check(end!=S::npos,"function");
 S name(rest.substr(0,end));
 rest.remove_prefix(end);
 if(rest.front()=='>'){
    rest.remove_prefix(1);
 }else{
    check(rest.starts_with("<parameter=")||rest.starts_with("</function>"),"function");
    while(!name.empty()&&std::string_view(" \t\r\n").find(name.back())!=S::npos)name.pop_back();
    ++repaired;
 }
 check(tools.contains(name)&&(forced.empty()||forced==name),"tool_choice");
 auto&schema=tools.at(name).at("parameters").as_object();
 auto props=get(schema,"properties",O{});O args;ws();
 while(rest.starts_with("<parameter=")){
 consume("<parameter=");auto k=take(">");check(!args.contains(k),"arguments");
 auto value=take("</parameter>");if(value.starts_with('\n'))value.erase(0,1);if(value.ends_with('\n'))value.pop_back();
 args[k]=valid(V(value),get(props.as_object(),k,O{}).as_object())?V(value):j::parse(value);ws();
 }
 consume("</function>");consume(close);ws();
 check(valid(args,schema),"arguments");O call{{"name",name},{"arguments",serialize(args)},{"call_id",uid("call_")}};
 if(namespaces.contains(name)){auto pos=name.find('.');call["namespace"]=name.substr(0,pos);call["name"]=name.substr(pos+1);}
 result.emplace_back(call);
 }
 check((parallel||result.size()<2)&&(!required||!result.empty()),"tool_choice");
 if(repaired)std::clog<<"tool_function_delimiter_repairs="<<repaired<<'\n';
 return result;
}
void Output::event(S k,O data){data["type"]="response."+k;data["sequence_number"]=seq++;emit(data);}
O Output::chat(A choices,V usage,bool chunk){
 O o{{"id",id},{"model",r.model},{"created",created},{"choices",choices},{"object",chunk?"chat.completion.chunk":"chat.completion"}};
 if(!usage.is_null()||r.usage)o["usage"]=usage;return o;
}
void Output::chunk(O delta,V reason){emit(chat(A{O{{"index",0},{"delta",delta},{"finish_reason",reason}}}));}
O Output::response(S status,V usage,V error){
 O o{{"id",id},{"object","response"},{"created_at",created},{"model",r.model},{"status",status},{"output",items},{"usage",usage},{"error",error},{"store",false},{"parallel_tool_calls",r.parallel},{"incomplete_details",nullptr}};
 if(status=="incomplete")o["incomplete_details"]=O{{"reason","max_output_tokens"}};return o;
}
void Output::failed(O error){
 if(terminal)return;
 terminal=true;
 if(!text.empty()){
   items[0].at("status")="incomplete";
   items[0].at("content").at(0).at("text")=text;
 }
 event("failed",{{"response",response("failed",nullptr,std::move(error))}});
}
void Output::start(){
 if(r.chat)chunk({{"role","assistant"},{"content",""}});
 else for(auto k:{"created","in_progress"})event(k,{{"response",response("in_progress")}});
}
void Output::append(S t){
 if(t.empty())return;
 if(r.chat)chunk({{"content",t}});
 else{
 if(text.empty()){
 items.emplace_back(O{{"id",mid},{"type","message"},{"role","assistant"},{"status","in_progress"},{"content",A{}}});
 event("output_item.added",{{"output_index",0},{"item",items[0]}});
 O part{{"type","output_text"},{"text",""},{"annotations",A{}}};
 items[0].at("content")=A{part};
 event("content_part.added",{{"item_id",mid},{"output_index",0},{"content_index",0},{"part",part}});
 }
 event("output_text.delta",{{"item_id",mid},{"output_index",0},{"content_index",0},{"delta",t},{"logprobs",A{}}});
 }
 text+=t;
}
void Output::push(S piece){
 if(!raw.empty()){raw+=piece;return;}
 pending+=piece;
 while(!pending.empty()){
 auto i=pending.find('<');
 if(i!=0){if(!thinking)append(pending.substr(0,i));pending.erase(0,i);continue;}
 constexpr std::string_view begin="<think>",end="</think>";
 if(pending.starts_with(begin)){
   if(thinking)throw Error("Nested reasoning marker",502,"invalid_model_output");
   thinking=true;pending.erase(0,begin.size());continue;
 }
 if(pending.starts_with(end)){thinking=false;pending.erase(0,end.size());continue;}
 if(begin.starts_with(pending)||end.starts_with(pending))return;
 if(!thinking){
   if(pending.starts_with(open)){raw.swap(pending);return;}
   if(open.starts_with(pending))return;
   append("<");
 }
 pending.erase(0,1);
 }
}
O Output::finish(int n,bool stopped,int reasoningTokens,O diagnostics){
 diagnostics["reasoning_tokens"]=reasoningTokens;
 if(reasoningTokens<0||reasoningTokens>n||(thinking&&stopped))
    throw Error("Invalid reasoning segment",502,"invalid_model_output");
 if(thinking)pending.clear();
 // push() buffers only undecided marker prefixes. A lone comparison
 // operator at a normal stop is ordinary text.
 if(!pending.empty() && pending!="<"){
    if(open.starts_with(pending))throw Error("Truncated tool call",502,"invalid_tool_call");
    if(stopped)throw Error("Incomplete reasoning marker",502,"invalid_model_output");
    pending.clear();
 }
 if(!stopped && pending=="<")pending.clear();
 if(!stopped&&!raw.empty())throw Error("Truncated tool call",502,"invalid_tool_call");
 append(pending);A calls;
 try{if(stopped)calls=r.calls(raw);}catch(...){throw Error("Invalid generated tool call",502,"invalid_tool_call");}
 O usage{{"total_tokens",tokens+n}},details{{"cached_tokens",cached}};
 if(r.chat){
 usage["prompt_tokens"]=tokens;usage["completion_tokens"]=n;usage["completion_tokens_details"]=std::move(diagnostics);usage["prompt_tokens_details"]=details;
 O msg{{"role","assistant"},{"content",text.empty()?V(nullptr):V(text)}};A tc;
 for(auto&v:calls){auto&f=v.as_object();auto key=f.at("call_id");f.erase("call_id");O x{{"id",key},{"type","function"},{"function",f}};tc.emplace_back(x);x["index"]=tc.size()-1;chunk({{"tool_calls",A{x}}});}
 if(!tc.empty())msg["tool_calls"]=tc;
 V reason=!stopped?"length":tc.empty()?"stop":"tool_calls";
 chunk({},reason);if(r.usage)emit(chat({},usage));return chat(A{O{{"index",0},{"message",msg},{"finish_reason",reason}}},usage,false);
 }
 usage["input_tokens"]=tokens;usage["output_tokens"]=n;usage["input_tokens_details"]=details;usage["output_tokens_details"]=std::move(diagnostics);
 S status=stopped?"completed":"incomplete";
 if(!text.empty()){
 auto&part=items[0].at("content").at(0).as_object();part["text"]=text;
 event("output_text.done",{{"item_id",mid},{"output_index",0},{"content_index",0},{"text",text},{"logprobs",A{}}});
 event("content_part.done",{{"item_id",mid},{"output_index",0},{"content_index",0},{"part",part}});
 items[0].at("status")=status;event("output_item.done",{{"output_index",0},{"item",items[0]}});
 }
 for(auto&v:calls){
 auto i=items.size();auto&f=v.as_object();auto args=f.at("arguments");auto key=uid("fc_");
 f["id"]=key;f["arguments"]="";f["status"]="in_progress";f["type"]="function_call";
 event("output_item.added",{{"output_index",i},{"item",f}});
 event("function_call_arguments.delta",{{"item_id",key},{"output_index",i},{"delta",args}});
 event("function_call_arguments.done",{{"item_id",key},{"output_index",i},{"arguments",args},{"name",f.at("name")}});
 f["arguments"]=args;f["status"]="completed";items.emplace_back(f);event("output_item.done",{{"output_index",i},{"item",f}});
 }
 auto result=response(status,usage);terminal=true;event(status,{{"response",result}});return result;
}
}
