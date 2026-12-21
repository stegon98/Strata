import sys
s=open(sys.argv[1]).read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
r('''    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {''','''    std::vector<int> tf_tail;
    if (const char* n = std::getenv("TF_N")) { need_logits = true; tf_tail.assign(prompt_ids.end() - std::atoi(n), prompt_ids.end()); prompt_ids.resize(prompt_ids.size() - tf_tail.size()); }
    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {''')
r('''    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;''','''    if (!tf_tail.empty()) {
        std::ofstream o(std::getenv("TF_OUT"), std::ios::binary);
        auto put = [&] { o.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * 4)); };
        put();
        for (int id : tf_tail) { if (!eng.forward_tokens(&id, 1, true, &logits, &next_id, err)) { std::fprintf(stderr, "TF ERROR %s\\n", err.c_str()); return 1; } put(); }
        std::ofstream t(std::string(std::getenv("TF_OUT")) + ".ids"); for (int id : tf_tail) t << id << "\\n";
        std::fprintf(stderr, "TF ok prompt=%zu tail=%zu vocab=%zu\\n", prompt_ids.size(), tf_tail.size(), logits.size());
        return 0;
    }
    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;''')
open(sys.argv[2],'w').write(s)
