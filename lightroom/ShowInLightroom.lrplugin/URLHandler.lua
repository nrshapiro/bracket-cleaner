-- Handles  lightroom://com.nrs.showinlrc/show?d=<folder>&n=<file>&n=<file>...
-- (or p=<full path>). Opens the photos' folder and selects them.
local LrApplication = import "LrApplication"
local LrApplicationView = import "LrApplicationView"
local LrDialogs = import "LrDialogs"
local LrTasks = import "LrTasks"

local TITLE = "Show in Lightroom"

local function decode(text)
    return (text:gsub("%%(%x%x)", function(hex) return string.char(tonumber(hex, 16)) end))
end

local function pathsFrom(url)
    local paths = {}
    for value in url:gmatch("[?&]p=([^&]*)") do
        paths[#paths + 1] = decode(value)
    end
    local dir = url:match("[?&]d=([^&]*)")
    if dir then
        dir = decode(dir)
        local slash = dir:find("\\", 1, true) and "\\" or "/"
        for value in url:gmatch("[?&]n=([^&]*)") do
            paths[#paths + 1] = dir .. slash .. decode(value)
        end
    end
    return paths
end

-- "E:\a\b\c.raf" -> "E:\a\b", "b", "c.raf"
local function split(path)
    local dir, name = path:match("^(.*)[/\\]([^/\\]+)$")
    if not dir then return nil end
    return dir, dir:match("([^/\\]+)$") or dir, name
end

local function normal(path)
    return (path:gsub("\\", "/"):gsub("/+$", ""):lower())
end

local function eachFolder(folders, visit)
    for _, folder in ipairs(folders) do
        visit(folder)
        eachFolder(folder:getChildren(), visit)
    end
end

-- Exact path first. If the catalog knows the folder by another route (a
-- junction), match on folder name and file name instead.
local function findPhotos(catalog, paths)
    local photos, missing = {}, {}
    for _, path in ipairs(paths) do
        local photo = catalog:findPhotoByPath(path)
        if photo then photos[#photos + 1] = photo else missing[#missing + 1] = path end
    end
    local byName = 0
    if #missing > 0 then
        local wanted, leaves = {}, {}
        for _, path in ipairs(missing) do
            local _, leaf, name = split(path)
            if leaf then
                wanted[(leaf .. "/" .. name):lower()] = true
                leaves[leaf:lower()] = true
            end
        end
        eachFolder(catalog:getFolders(), function(folder)
            local leaf = folder:getName():lower()
            if not leaves[leaf] then return end
            for _, photo in ipairs(folder:getPhotos(false)) do
                local _, _, name = split(photo:getRawMetadata("path"))
                local key = name and (leaf .. "/" .. name:lower())
                if key and wanted[key] then
                    wanted[key] = nil
                    photos[#photos + 1] = photo
                    byName = byName + 1
                end
            end
        end)
    end
    return photos, byName
end

local function show(url)
    local paths = pathsFrom(url)
    if #paths == 0 then
        LrDialogs.message(TITLE, "The link arrived, but it named no photos:\n" .. url, "warning")
        return
    end
    local catalog = LrApplication.activeCatalog()
    local photos, byName = findPhotos(catalog, paths)
    if #photos == 0 then
        LrDialogs.message(TITLE, "The link arrived, but none of these is in the open catalog:\n"
            .. table.concat(paths, "\n"), "warning")
        return
    end

    local dir = split(photos[1]:getRawMetadata("path"))
    local target
    eachFolder(catalog:getFolders(), function(folder)
        if not target and normal(folder:getPath()) == normal(dir) then target = folder end
    end)

    LrApplicationView.switchToModule("library")
    if target then catalog:setActiveSources({ target }) end
    LrApplicationView.showView("grid")
    LrTasks.sleep(0.3)
    catalog:setSelectedPhotos(photos[1], photos)

    if #photos == #paths and target then
        LrDialogs.showBezel(string.format("%d photo(s) selected", #photos))
    else
        LrDialogs.message(TITLE, string.format("Found %d of %d photo(s).\nFolder %s: %s",
            #photos, #paths, target and "opened" or "NOT found", dir), "warning")
    end
end

return {
    URLHandler = function(url)
        LrTasks.startAsyncTask(function()
            local ok, err = LrTasks.pcall(show, url)
            if not ok then
                LrDialogs.message(TITLE, "Error: " .. tostring(err), "critical")
            end
        end)
    end,
}
